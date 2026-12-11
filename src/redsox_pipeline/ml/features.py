"""Feature engineering for P(whiff | swing).

Leakage rules
-------------
* Only information known when the pitch is released is used. Outcome columns
  (``LEAKAGE_COLUMNS``) are never features.
* Pitcher fastball baseline: expanding mean over the pitcher's FF/SI thrown
  *before* this pitch (chronological order game_date, game_pk, at_bat_index,
  pitch_number). It describes pitch characteristics, not outcomes.
* Batter whiff tendency: empirical-Bayes shrunk whiff rate over the batter's
  swings on *strictly earlier dates* (same-day games are excluded, because the
  schema has no start time to order doubleheaders).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

SWING_DESCRIPTIONS = {
    "swinging_strike", "swinging_strike_blocked", "foul", "foul_tip", "hit_into_play",
    "foul_bunt", "missed_bunt", "bunt_foul_tip",
}
BUNT_DESCRIPTIONS = {"foul_bunt", "missed_bunt", "bunt_foul_tip"}
WHIFF_DESCRIPTIONS = {"swinging_strike", "swinging_strike_blocked"}   # same as mart.pitcher_arsenal_season
EXCLUDED_PITCH_CODES = {"AB", "AS", "UN"}                             # no pitch thrown / unknown
EXCLUDED_FAMILIES = {"other"}                                         # EP / FA / KN: tiny, atypical
HARD_FASTBALLS = {"FF", "SI"}                                         # pitcher's primary fastball
FAMILIES = ["fastball", "breaking", "offspeed"]                       # 'fastball' = reference level

# Known only after the pitch is thrown -> must never be a feature.
LEAKAGE_COLUMNS = {
    "description", "launch_speed", "launch_angle", "hit_distance", "bb_type",
    "event_type", "rbi", "whiff", "is_swing", "zone",   # zone is a post-hoc Statcast label of plate_x/z
}

# Physics features, nested by pitch family in the model (one slope per family).
FASTBALL_PHYSICS = ["release_speed", "ivb_in", "hb_arm_in", "spin_k", "release_extension",
                    "release_height", "release_side_arm"]
SECONDARY_PHYSICS = ["velo_diff_fb", "ivb_diff_fb", "hb_diff_fb", "spin_k", "release_extension",
                     "release_height", "release_side_arm"]
# Box-Tidwell flagged these as non-linear in the logit; the model adds a centred
# within-family quadratic for each (validation log loss 0.4304 -> 0.4281).
QUADRATIC_PHYSICS = {"fastball": ["release_speed", "ivb_in", "release_extension"]}
LOCATION_FEATURES = ["plate_z_norm", "plate_x_inside"]
# Count states with < 50 training swings are merged into the adjacent state with
# the same number of strikes (3-0 had 31 swings and made its coefficient unstable).
COUNT_MERGE = {"2-0": "2-0/3-0", "3-0": "2-0/3-0"}
NUMERIC_CONTROLS = ["batter_whiff_logit"]
CATEGORICAL_FEATURES = ["pitch_family", "count_state", "same_side"]

RAW_REQUIRED = ["release_speed", "release_spin_rate", "release_extension", "release_pos_x",
                "release_pos_z", "pfx_x", "pfx_z", "plate_x", "plate_z", "sz_top", "sz_bot"]

# Strike-zone half width in feet (17 in plate / 2 + ball radius ~1.45 in).
ZONE_HALF_WIDTH_FT = (17 / 2 + 1.45) / 12


def model_input_columns() -> list[str]:
    """Columns the sklearn pipeline expects (engineered, pre-transform)."""
    nested = sorted(set(FASTBALL_PHYSICS) | set(SECONDARY_PHYSICS))
    return nested + LOCATION_FEATURES + NUMERIC_CONTROLS + CATEGORICAL_FEATURES


PITCH_QUERY = """
SELECT p.game_pk, p.at_bat_index, p.pitch_number, p.pitcher_id, p.batter_id,
       p.pitch_type_code, t.pitch_family, p.balls, p.strikes,
       p.release_speed, p.release_spin_rate, p.spin_axis, p.release_extension,
       p.release_pos_x, p.release_pos_z, p.pfx_x, p.pfx_z, p.plate_x, p.plate_z,
       p.sz_top, p.sz_bot, p.zone, p.description,
       g.game_date, g.season, pp.throws AS p_throws, pb.bats AS b_bats,
       pp.full_name AS pitcher_name, pb.full_name AS batter_name
  FROM core.fact_pitch p
  JOIN core.dim_game g USING (game_pk)
  JOIN core.dim_pitch_type t USING (pitch_type_code)
  JOIN core.dim_player pp ON pp.player_id = p.pitcher_id
  JOIN core.dim_player pb ON pb.player_id = p.batter_id
 WHERE g.season = :season AND g.game_type = 'R'
"""


def load_pitches(engine: Engine, season: int) -> pd.DataFrame:
    """All pitches of the season (not only swings: baselines use every pitch)."""
    with engine.connect() as conn:
        df = pd.read_sql(text(PITCH_QUERY), conn, params={"season": season})
    df["game_date"] = pd.to_datetime(df["game_date"]).dt.date
    for c in ["release_speed", "release_extension", "release_pos_x", "release_pos_z", "pfx_x",
              "pfx_z", "plate_x", "plate_z", "sz_top", "sz_bot"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return sort_chronologically(df)


def sort_chronologically(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["game_date", "game_pk", "at_bat_index", "pitch_number"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------
def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["is_swing"] = out["description"].isin(SWING_DESCRIPTIONS) & ~out["description"].isin(BUNT_DESCRIPTIONS)
    out["whiff"] = out["description"].isin(WHIFF_DESCRIPTIONS).astype(int)
    return out


def in_model_scope(df: pd.DataFrame) -> pd.Series:
    """Swings (no bunts) on real, classified pitches."""
    return (df["is_swing"] & ~df["pitch_type_code"].isin(EXCLUDED_PITCH_CODES)
            & ~df["pitch_family"].isin(EXCLUDED_FAMILIES))


# ---------------------------------------------------------------------------
# Handedness / geometry
# ---------------------------------------------------------------------------
def batter_side(b_bats: pd.Series, p_throws: pd.Series) -> pd.Series:
    """Side the batter hits from. Switch hitters are assumed to bat opposite the pitcher."""
    opposite = p_throws.map({"R": "L", "L": "R"})
    return b_bats.where(b_bats.isin(["L", "R"]), opposite)


def arm_side_sign(p_throws: pd.Series) -> pd.Series:
    """+1 makes horizontal values positive toward the pitcher's arm side.

    Statcast x is from the catcher's view: a RHP's arm side is negative x.
    """
    return p_throws.map({"R": -1.0, "L": 1.0}).fillna(-1.0)


def add_geometry(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    sign = arm_side_sign(out["p_throws"])
    out["batter_side"] = batter_side(out["b_bats"], out["p_throws"])
    out["same_side"] = (out["batter_side"] == out["p_throws"]).map({True: "same", False: "opposite"})
    out["ivb_in"] = out["pfx_z"] * 12
    out["hb_arm_in"] = out["pfx_x"] * 12 * sign
    out["release_side_arm"] = out["release_pos_x"] * sign
    out["release_height"] = out["release_pos_z"]
    out["spin_k"] = out["release_spin_rate"] / 1000
    height = (out["sz_top"] - out["sz_bot"]).where(lambda h: h > 0)
    out["plate_z_norm"] = (out["plate_z"] - out["sz_bot"]) / height   # 0 = bottom, 1 = top of zone
    # positive = toward the batter (inside). RHB stands at negative x from the catcher's view.
    out["plate_x_inside"] = out["plate_x"] * out["batter_side"].map({"R": -1.0, "L": 1.0})
    count = out["balls"].astype(int).astype(str) + "-" + out["strikes"].astype(int).astype(str)
    out["count_state"] = count.replace(COUNT_MERGE)
    return out


# ---------------------------------------------------------------------------
# Leak-free historical features
# ---------------------------------------------------------------------------
def add_fastball_baseline(df: pd.DataFrame, fallback: dict[str, float]) -> pd.DataFrame:
    """Pitcher's FF/SI mean velo / IVB / arm-side HB over pitches thrown *before* this one.

    ``df`` must be in chronological order. When the pitcher has no earlier
    fastball, the training-period league fastball mean (``fallback``) is used and
    ``fb_baseline_imputed`` is set.
    """
    out = df.copy()
    is_fb = out["pitch_type_code"].isin(HARD_FASTBALLS)
    pid = out["pitcher_id"]
    for src, dst in [("release_speed", "fb_velo"), ("ivb_in", "fb_ivb"), ("hb_arm_in", "fb_hb")]:
        val = out[src].where(is_fb)
        present = val.notna().astype(int)
        # running totals *including* this pitch, minus this pitch = strictly earlier pitches
        prior_sum = val.fillna(0).groupby(pid).cumsum() - val.fillna(0)
        prior_cnt = present.groupby(pid).cumsum() - present
        out[dst] = prior_sum / prior_cnt.where(prior_cnt > 0)
    out["fb_baseline_imputed"] = out["fb_velo"].isna()
    for dst, key in [("fb_velo", "velo"), ("fb_ivb", "ivb"), ("fb_hb", "hb")]:
        out[dst] = out[dst].fillna(fallback[key])
    out["velo_diff_fb"] = out["release_speed"] - out["fb_velo"]
    out["ivb_diff_fb"] = out["ivb_in"] - out["fb_ivb"]
    out["hb_diff_fb"] = out["hb_arm_in"] - out["fb_hb"]
    return out


def fastball_fallback(df: pd.DataFrame, until: date) -> dict[str, float]:
    m = df[(df["game_date"] <= until) & df["pitch_type_code"].isin(HARD_FASTBALLS)]
    return {"velo": float(m["release_speed"].mean()), "ivb": float(m["ivb_in"].mean()),
            "hb": float(m["hb_arm_in"].mean())}


@dataclass
class BatterPrior:
    """Beta prior for batter whiff rate, fitted on the training period by method of moments."""
    mean: float
    strength: float           # pseudo-swings (alpha + beta)
    min_swings: int = 30
    notes: dict = field(default_factory=dict)


def fit_batter_prior(swings: pd.DataFrame, until: date, min_swings: int = 30) -> BatterPrior:
    """Method-of-moments Beta(alpha, beta) over batters with >= min_swings training swings.

    Observed variance of batter rates = true between-batter variance + binomial noise;
    strength = m(1-m)/var_true - 1.
    """
    tr = swings[swings["game_date"] <= until]
    g = tr.groupby("batter_id")["whiff"].agg(["sum", "count"])
    g = g[g["count"] >= min_swings]
    m = tr["whiff"].mean()
    rates = g["sum"] / g["count"]
    noise = (m * (1 - m) / g["count"]).mean()
    var_true = max(rates.var(ddof=1) - noise, 1e-6)
    strength = float(np.clip(m * (1 - m) / var_true - 1, 5, 2000))
    return BatterPrior(mean=float(m), strength=strength, min_swings=min_swings,
                       notes={"batters_used": int(len(g)), "observed_var": float(rates.var(ddof=1)),
                              "noise_var": float(noise), "true_var": float(var_true)})


def add_batter_tendency(swings: pd.DataFrame, prior: BatterPrior) -> pd.DataFrame:
    """Shrunk whiff rate from the batter's swings on strictly earlier dates."""
    out = swings.copy()
    daily = out.groupby(["batter_id", "game_date"])["whiff"].agg(["sum", "count"]).reset_index()
    daily = daily.sort_values(["batter_id", "game_date"])
    daily["prior_whiffs"] = daily.groupby("batter_id")["sum"].cumsum() - daily["sum"]
    daily["prior_swings"] = daily.groupby("batter_id")["count"].cumsum() - daily["count"]
    out = out.merge(daily[["batter_id", "game_date", "prior_whiffs", "prior_swings"]],
                    on=["batter_id", "game_date"], how="left")
    a = prior.mean * prior.strength
    rate = (out["prior_whiffs"] + a) / (out["prior_swings"] + prior.strength)
    out["batter_whiff_rate"] = rate
    out["batter_whiff_logit"] = np.log(rate / (1 - rate))
    return out


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
@dataclass
class FeatureReport:
    pitches_in: int = 0
    swings: int = 0
    excluded_bunts: int = 0
    excluded_placeholder_or_other: int = 0
    dropped_missing: int = 0
    fb_baseline_imputed: int = 0
    rows_out: int = 0


def build_model_frame(pitches: pd.DataFrame, train_end: date, prior: BatterPrior | None = None
                      ) -> tuple[pd.DataFrame, BatterPrior, dict[str, float], FeatureReport]:
    """All pitches -> one row per in-scope swing with model inputs + label + ids."""
    rep = FeatureReport(pitches_in=len(pitches))
    df = add_geometry(add_labels(sort_chronologically(pitches)))
    fallback = fastball_fallback(df, train_end)
    df = add_fastball_baseline(df, fallback)

    swings_all = df[df["description"].isin(SWING_DESCRIPTIONS)]
    rep.excluded_bunts = int(swings_all["description"].isin(BUNT_DESCRIPTIONS).sum())
    swing = df[df["is_swing"]]
    rep.swings = len(swing)
    scope = swing[in_model_scope(swing)]
    rep.excluded_placeholder_or_other = len(swing) - len(scope)

    prior = prior or fit_batter_prior(scope, train_end)
    scope = add_batter_tendency(scope, prior)

    required = RAW_REQUIRED + model_input_columns()
    missing = scope[required].isna().any(axis=1)
    rep.dropped_missing = int(missing.sum())
    scope = scope[~missing].reset_index(drop=True)
    rep.fb_baseline_imputed = int(scope["fb_baseline_imputed"].sum())
    rep.rows_out = len(scope)
    return scope, prior, fallback, rep


def assert_no_leakage(columns: list[str]) -> None:
    leaked = sorted(set(columns) & LEAKAGE_COLUMNS)
    if leaked:
        raise ValueError(f"leakage columns used as features: {leaked}")


# ---------------------------------------------------------------------------
# Time split
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TimeSplit:
    train_end: date
    valid_end: date

    def assign(self, game_date: pd.Series) -> pd.Series:
        d = pd.to_datetime(game_date).dt.date
        return pd.Series(np.select([d <= self.train_end, d <= self.valid_end], ["train", "valid"], "test"),
                         index=game_date.index)


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby("split", sort=False)
              .agg(rows=("whiff", "size"), whiff_rate=("whiff", "mean"), games=("game_pk", "nunique"),
                   first_date=("game_date", "min"), last_date=("game_date", "max"))
              .reindex(["train", "valid", "test"]))


def check_split_integrity(df: pd.DataFrame) -> tuple[bool, str]:
    """No date overlap between splits and no game spans two splits."""
    games_multi = df.groupby("game_pk")["split"].nunique()
    bad_games = int((games_multi > 1).sum())
    ranges = df.groupby("split")["game_date"].agg(["min", "max"])
    order_ok = (ranges.loc["train", "max"] < ranges.loc["valid", "min"]
                and ranges.loc["valid", "max"] < ranges.loc["test", "min"])
    return bad_games == 0 and bool(order_ok), f"games_in_multiple_splits={bad_games}, ordered={order_ok}"
