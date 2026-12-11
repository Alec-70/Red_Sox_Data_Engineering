"""Driver (factor) analysis: odds ratios, per-unit effects, AME, PDP, WoE/IV, VIF, Box-Tidwell."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.pipeline import Pipeline
from statsmodels.stats.outliers_influence import variance_inflation_factor

from . import features as F

UNITS = {
    "release_speed": "mph", "velo_diff_fb": "mph", "ivb_in": "in", "ivb_diff_fb": "in",
    "hb_arm_in": "in", "hb_diff_fb": "in", "spin_k": "100 rpm", "release_extension": "ft",
    "release_height": "ft", "release_side_arm": "ft", "batter_whiff_logit": "logit",
}
# Business units: the "per unit" effect is per UNIT_SCALE[col] of the raw column
# (spin_k is stored in 1000 rpm, reported per 100 rpm).
UNIT_SCALE = {"spin_k": 0.1}
LABELS_EN = {
    "release_speed": "velocity", "velo_diff_fb": "velo gap to primary FB", "ivb_in": "induced vertical break",
    "ivb_diff_fb": "IVB gap to primary FB", "hb_arm_in": "arm-side horizontal break",
    "hb_diff_fb": "HB gap to primary FB", "spin_k": "spin rate", "release_extension": "extension",
    "release_height": "release height", "release_side_arm": "release side (arm side)",
    "batter_whiff_logit": "batter whiff tendency",
}


# ---------------------------------------------------------------------------
# Coefficients / odds ratios
# ---------------------------------------------------------------------------
def coefficient_table(inference_result, pipe: Pipeline) -> pd.DataFrame:
    """statsmodels coefficients with 95% CI, odds ratios and per-physical-unit ORs.

    Nested physics columns are z-scores within family, so beta / sd_family is the
    log-odds change per one physical unit (1 mph, 1 inch, ...).
    """
    r = inference_result
    ci = r.conf_int()
    t = pd.DataFrame({"coef": r.params, "se": r.bse, "z": r.tvalues, "p_value": r.pvalues,
                      "ci_low": ci[0], "ci_high": ci[1]})
    t["odds_ratio"] = np.exp(t["coef"])
    t["or_ci_low"], t["or_ci_high"] = np.exp(t["ci_low"]), np.exp(t["ci_high"])
    t["family"], t["feature"], t["group"] = None, t.index, "other"
    scaler = pipe.named_steps["prep"].named_transformers_["phys"]
    sd_lookup = {}
    for fam, (_, sd) in scaler.stats_.items():
        for col, v in sd.items():
            sd_lookup[f"{fam}:{col}"] = (fam, col, float(v))
    unit_coef = []
    for name in t.index:
        if name in sd_lookup:
            fam, col, sd = sd_lookup[name]
            t.loc[name, ["family", "feature", "group"]] = [fam, col, "physics"]
            unit_coef.append(t.loc[name, "coef"] / sd * UNIT_SCALE.get(col, 1.0))
        else:
            if ":" in name and name.endswith("^2"):
                fam, col = name[:-2].split(":", 1)
                t.loc[name, ["family", "feature", "group"]] = [fam, col, "physics_sq"]
            elif name.startswith("count_state_"):
                t.loc[name, "group"] = "count"
            elif name.startswith("pitch_family_"):
                t.loc[name, "group"] = "family"
            elif name.startswith("plate_"):
                t.loc[name, "group"] = "location"
            elif name in F.NUMERIC_CONTROLS:
                t.loc[name, "group"] = "control"
            unit_coef.append(np.nan)
    t["coef_per_unit"] = unit_coef
    t["or_per_unit"] = np.exp(t["coef_per_unit"])
    t["pct_odds_change_per_unit"] = (t["or_per_unit"] - 1) * 100
    t["unit"] = t["feature"].map(UNITS)
    t["label_en"] = t["feature"].map(LABELS_EN)
    t["significant_5pct"] = t["p_value"] < 0.05
    return t


def standardized_importance(pipe: Pipeline) -> pd.DataFrame:
    """|coef| of the penalised sklearn model on the standardised design, ranked."""
    names = pipe.named_steps["prep"].get_feature_names_out()
    coef = pipe.named_steps["clf"].coef_[0]
    df = pd.DataFrame({"term": names, "std_coef": coef})
    df["abs"] = df["std_coef"].abs()
    return df.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Marginal effects and partial dependence (through the full pipeline)
# ---------------------------------------------------------------------------
AME_SPECS = [  # (family, column, delta, label_en)
    ("fastball", "release_speed", 1.0, "Fastball velocity +1 mph"),
    ("fastball", "ivb_in", 1.0, "Fastball IVB +1 in"),
    ("fastball", "hb_arm_in", 1.0, "Fastball arm-side run +1 in"),
    ("fastball", "spin_k", 0.1, "Fastball spin +100 rpm"),
    ("breaking", "velo_diff_fb", -1.0, "Breaking: velo gap to FB +1 mph"),
    ("breaking", "ivb_diff_fb", -1.0, "Breaking: 1 in more drop than FB"),
    ("offspeed", "velo_diff_fb", -1.0, "Offspeed: velo gap to FB +1 mph"),
    ("offspeed", "ivb_diff_fb", -1.0, "Offspeed: 1 in more drop than FB"),
    (None, "batter_whiff_logit", 0.1, "Batter whiff tendency logit +0.1"),
]


def average_marginal_effects(pipe: Pipeline, X: pd.DataFrame, specs=AME_SPECS) -> pd.DataFrame:
    """Finite-difference AME in probability points, on the rows of the relevant family."""
    rows = []
    for fam, col, delta, label_en in specs:
        sub = X if fam is None else X[X["pitch_family"] == fam]
        if sub.empty:
            continue
        base = pipe.predict_proba(sub)[:, 1]
        bumped = sub.copy()
        bumped[col] = bumped[col] + delta
        new = pipe.predict_proba(bumped)[:, 1]
        rows.append({"family": fam or "all", "feature": col, "delta": delta, "label_en": label_en,
                     "ame_pp": float(np.mean(new - base) * 100), "n": len(sub),
                     "base_rate_pred": float(base.mean())})
    return pd.DataFrame(rows)


def partial_dependence(pipe: Pipeline, X: pd.DataFrame, col: str, family: str | None = None,
                       grid_size: int = 25, q: tuple[float, float] = (0.05, 0.95),
                       sample: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Average predicted probability when ``col`` is set to each grid value (PDP)."""
    sub = X if family is None else X[X["pitch_family"] == family]
    if len(sub) > sample:
        sub = sub.sample(sample, random_state=seed)
    grid = np.linspace(*sub[col].quantile(list(q)).to_numpy(), grid_size)
    out = []
    for g in grid:
        tmp = sub.copy()
        tmp[col] = g
        out.append({"value": g, "pred": float(pipe.predict_proba(tmp)[:, 1].mean())})
    return pd.DataFrame(out).assign(feature=col, family=family or "all")


def location_surface(pipe: Pipeline, X: pd.DataFrame, batter_side: str, family: str | None = None,
                     nx: int = 30, nz: int = 30, sample: int = 1500, seed: int = 0) -> pd.DataFrame:
    """Average predicted whiff probability over a plate_x x plate_z grid (catcher's view)."""
    sub = X if family is None else X[X["pitch_family"] == family]
    sub = sub.sample(min(sample, len(sub)), random_state=seed)
    xs, zs = np.linspace(-1.5, 1.5, nx), np.linspace(-0.5, 1.5, nz)
    sign = -1.0 if batter_side == "R" else 1.0
    rows = []
    for zv in zs:
        for xv in xs:
            tmp = sub.copy()
            tmp["plate_x_inside"] = xv * sign
            tmp["plate_z_norm"] = zv
            rows.append({"plate_x": xv, "plate_z_norm": zv, "pred": float(pipe.predict_proba(tmp)[:, 1].mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# WoE / IV
# ---------------------------------------------------------------------------
def woe_iv(x: pd.Series, y: pd.Series, bins: int = 10) -> tuple[pd.DataFrame, float]:
    """Quantile-binned Weight of Evidence. Convention: event = whiff,
    WoE = ln(%events / %non-events) (positive -> more whiffs), IV = sum((%e - %ne) * WoE).
    0.5 is added to empty cells."""
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    d["bin"] = pd.qcut(d["x"], q=bins, duplicates="drop")
    g = d.groupby("bin", observed=True)["y"].agg(n="size", events="sum")
    g["non_events"] = g["n"] - g["events"]
    e = (g["events"] + 0.5) / (g["events"].sum() + 0.5 * len(g))
    ne = (g["non_events"] + 0.5) / (g["non_events"].sum() + 0.5 * len(g))
    g["event_rate"] = g["events"] / g["n"]
    g["woe"] = np.log(e / ne)
    g["iv_part"] = (e - ne) * g["woe"]
    return g.reset_index(), float(g["iv_part"].sum())


IV_BANDS = ["not predictive", "weak", "medium", "strong", "suspicious (check leakage)"]


def iv_strength(iv: float) -> str:
    """Conventional credit-scoring bands: < 0.02, 0.02-0.1, 0.1-0.3, 0.3-0.5, >= 0.5."""
    i = 0 if iv < 0.02 else 1 if iv < 0.1 else 2 if iv < 0.3 else 3 if iv < 0.5 else 4
    return IV_BANDS[i]


def iv_summary(df: pd.DataFrame, columns: list[str], target: str = "whiff",
               by_family: bool = True) -> pd.DataFrame:
    rows = []
    groups = df.groupby("pitch_family") if by_family else [("all", df)]
    for fam, sub in groups:
        for c in columns:
            if c not in sub or sub[c].nunique() < 3:
                continue
            _, iv = woe_iv(sub[c], sub[target])
            rows.append({"family": fam, "feature": c, "label_en": LABELS_EN.get(c, c),
                         "iv": iv, "strength": iv_strength(iv)})
    return pd.DataFrame(rows).sort_values(["family", "iv"], ascending=[True, False]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Multicollinearity and logit linearity
# ---------------------------------------------------------------------------
def vif_table(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    X = sm.add_constant(df[columns].astype(float), has_constant="add").to_numpy()
    vals = [variance_inflation_factor(X, i + 1) for i in range(len(columns))]
    return pd.DataFrame({"feature": columns, "vif": vals}).sort_values("vif", ascending=False)


def vif_by_family(df: pd.DataFrame) -> pd.DataFrame:
    """VIF of each family's nested physics block plus the location / control columns."""
    out = []
    spec = {"fastball": F.FASTBALL_PHYSICS, "breaking": F.SECONDARY_PHYSICS, "offspeed": F.SECONDARY_PHYSICS}
    for fam, cols in spec.items():
        sub = df[df["pitch_family"] == fam]
        t = vif_table(sub, cols + F.LOCATION_FEATURES + F.NUMERIC_CONTROLS)
        out.append(t.assign(family=fam))
    return pd.concat(out, ignore_index=True)


def binned_logit(x: pd.Series, y: pd.Series, bins: int = 10) -> pd.DataFrame:
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    d["bin"] = pd.qcut(d["x"], q=bins, duplicates="drop")
    g = d.groupby("bin", observed=True).agg(x_mean=("x", "mean"), events=("y", "sum"), n=("y", "size"))
    g["emp_logit"] = np.log((g["events"] + 0.5) / (g["n"] - g["events"] + 0.5))
    return g.reset_index(drop=True)


def box_tidwell(df: pd.DataFrame, family: str, columns: list[str], target: str = "whiff") -> pd.DataFrame:
    """Box-Tidwell: add x*ln(x) (x shifted to be positive) for each continuous column
    to a model with all columns; a significant term signals non-linearity in the logit."""
    sub = df[df["pitch_family"] == family]
    X = sub[columns].astype(float)
    Xs = (X - X.min() + 1.0)
    terms = Xs * np.log(Xs)
    terms.columns = [f"{c}__xlnx" for c in columns]
    design = sm.add_constant(pd.concat([Xs, terms], axis=1), has_constant="add")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sm.Logit(sub[target].astype(float), design).fit(disp=0, maxiter=200)
    rows = []
    for c in columns:
        t = f"{c}__xlnx"
        rows.append({"family": family, "feature": c, "xlnx_coef": res.params[t], "p_value": res.pvalues[t]})
    return pd.DataFrame(rows)
