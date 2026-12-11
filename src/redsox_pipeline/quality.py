"""Data-quality checks run on the cleaned frames *before* loading.

Each check is either
* ``blocking`` - failure means the data would violate a DB constraint or is
  structurally wrong; the load is aborted, or
* ``warning``  - failure is recorded in ``etl.data_quality_result`` and the
  pipeline continues.

``etl.data_quality_result`` has no severity column, so the severity is encoded
as a prefix of ``check_name`` (``blocking:pk_unique``, ``warning:null_rate:...``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from .clean import PITCH_RANGE_RULES, PRIMARY_KEYS

BLOCKING = "blocking"
WARNING = "warning"


@dataclass
class CheckResult:
    table_name: str
    check: str
    severity: str
    passed: bool
    failing_rows: int
    detail: str = ""

    @property
    def check_name(self) -> str:
        return f"{self.severity}:{self.check}"


# ---------------------------------------------------------------------------
# Generic checks
# ---------------------------------------------------------------------------
def check_pk_unique(df: pd.DataFrame, table: str, cols: list[str]) -> CheckResult:
    n = int(df.duplicated(cols, keep=False).sum())
    return CheckResult(table, "pk_unique", BLOCKING, n == 0, n, f"key={cols}")


def check_not_null(df: pd.DataFrame, table: str, cols: Iterable[str]) -> list[CheckResult]:
    out = []
    for c in cols:
        n = int(df[c].isna().sum())
        out.append(CheckResult(table, f"not_null:{c}", BLOCKING, n == 0, n))
    return out


def check_fk(child: pd.DataFrame, table: str, child_cols: list[str],
             parent: pd.DataFrame, parent_table: str, parent_cols: list[str]) -> CheckResult:
    """Every non-null child key must exist in the parent frame."""
    c = child[child_cols].dropna()
    p = parent[parent_cols].drop_duplicates()
    p.columns = child_cols
    m = c.merge(p.assign(_ok=True), on=child_cols, how="left")
    n = int(m["_ok"].isna().sum())
    return CheckResult(table, f"fk:{'+'.join(child_cols)}->{parent_table}", BLOCKING, n == 0, n)


def check_null_rate(df: pd.DataFrame, table: str, col: str, max_rate: float,
                    mask: pd.Series | None = None) -> CheckResult:
    s = df[col] if mask is None else df.loc[mask, col]
    n = int(s.isna().sum())
    rate = n / len(s) if len(s) else 0.0
    return CheckResult(table, f"null_rate:{col}<={max_rate:.0%}", WARNING, rate <= max_rate, n,
                       f"null_rate={rate:.2%}")


def check_range(df: pd.DataFrame, table: str, col: str, lo: float, hi: float,
                severity: str = BLOCKING) -> CheckResult:
    v = pd.to_numeric(df[col], errors="coerce")
    n = int((v.notna() & ((v < lo) | (v > hi))).sum())
    return CheckResult(table, f"range:{col}[{lo},{hi}]", severity, n == 0, n)


def check_allowed(df: pd.DataFrame, table: str, col: str, allowed: set) -> CheckResult:
    n = int((df[col].notna() & ~df[col].isin(allowed)).sum())
    return CheckResult(table, f"allowed_values:{col}", BLOCKING, n == 0, n, str(sorted(allowed)))


# ---------------------------------------------------------------------------
# Domain checks
# ---------------------------------------------------------------------------
def check_pitch_count_reconciliation(pitches: pd.DataFrame, feed_counts: pd.DataFrame) -> CheckResult:
    """Statcast rows per game vs feed pitch-sequence events (thrown + automatic balls)."""
    sc = pitches.groupby("game_pk").size().rename("statcast_pitches").reset_index()
    sc["game_pk"] = sc["game_pk"].astype("int64")
    fc = feed_counts.copy()
    fc["game_pk"] = fc["game_pk"].astype("int64")
    m = fc.merge(sc, on="game_pk", how="outer").fillna(0)
    diff = m[m["statcast_pitches"] != m["feed_pitch_events"]]
    detail = "; ".join(f"{int(r.game_pk)}: feed={int(r.feed_pitch_events)} statcast={int(r.statcast_pitches)}"
                       for r in diff.itertuples())[:500]
    return CheckResult("core.fact_pitch", "statcast_vs_feed_pitch_count_per_game", WARNING,
                       diff.empty, len(diff), detail)


def check_pitch_batter_alignment(pitches: pd.DataFrame, pas: pd.DataFrame) -> CheckResult:
    """at_bat_number -> at_bat_index mapping must put each pitch in a PA with the same batter.
    A mismatch means the numbering rule is wrong, so this is blocking."""
    m = pitches[["game_pk", "at_bat_index", "batter_id"]].merge(
        pas[["game_pk", "at_bat_index", "batter_id"]], on=["game_pk", "at_bat_index"],
        how="inner", suffixes=("", "_pa"))
    n = int((m["batter_id"] != m["batter_id_pa"]).sum())
    return CheckResult("core.fact_pitch", "at_bat_alignment_batter_matches_pa", BLOCKING, n == 0, n)


def check_runners_vs_statcast(pas: pd.DataFrame, sc_runners: pd.DataFrame) -> CheckResult:
    m = pas[["game_pk", "at_bat_index", "runners_before"]].merge(
        sc_runners, on=["game_pk", "at_bat_index"], how="inner")
    n = int((m["runners_before"] != m["statcast_runners"]).sum())
    return CheckResult("core.fact_plate_appearance", "runners_before_matches_statcast_first_pitch",
                       WARNING, n == 0, n, f"compared={len(m)}")


def count_check(table: str, name: str, n: int, severity: str = WARNING, detail: str = "") -> CheckResult:
    """Record a count of rows removed / repaired during cleaning."""
    return CheckResult(table, name, severity, n == 0, int(n), detail)


# ---------------------------------------------------------------------------
# Suite
# ---------------------------------------------------------------------------
NOT_NULL = {
    "core.dim_team": ["team_id", "abbreviation", "team_name"],
    "core.dim_venue": ["venue_id", "venue_name"],
    "core.dim_player": ["player_id", "full_name"],
    "core.player_team_history": ["player_id", "team_id", "roster_status", "valid_from", "is_current"],
    "core.dim_pitch_type": ["pitch_type_code", "pitch_type_name", "pitch_family"],
    "core.dim_game": ["game_pk", "game_date", "season", "game_type", "home_team_id",
                      "away_team_id", "status"],
    "core.fact_plate_appearance": ["game_pk", "at_bat_index", "batter_id", "pitcher_id",
                                   "batting_team_id", "inning", "half_inning", "outs_before"],
    "core.fact_pitch": ["game_pk", "at_bat_index", "pitch_number", "pitcher_id", "batter_id",
                        "balls", "strikes"],
}


def run_core_checks(t: dict[str, pd.DataFrame]) -> list[CheckResult]:
    """Structural checks that mirror the schema's PK / NOT NULL / FK / CHECK constraints."""
    res: list[CheckResult] = []
    for table, df in t.items():
        res.append(check_pk_unique(df, table, PRIMARY_KEYS[table]))
        res.extend(check_not_null(df, table, NOT_NULL[table]))

    players, games, teams = t["core.dim_player"], t["core.dim_game"], t["core.dim_team"]
    pa, pitch = t["core.fact_plate_appearance"], t["core.fact_pitch"]
    hist, ptypes, venues = t["core.player_team_history"], t["core.dim_pitch_type"], t["core.dim_venue"]

    res += [
        check_fk(games, "core.dim_game", ["home_team_id"], teams, "core.dim_team", ["team_id"]),
        check_fk(games, "core.dim_game", ["away_team_id"], teams, "core.dim_team", ["team_id"]),
        check_fk(games, "core.dim_game", ["venue_id"], venues, "core.dim_venue", ["venue_id"]),
        check_fk(hist, "core.player_team_history", ["player_id"], players, "core.dim_player", ["player_id"]),
        check_fk(hist, "core.player_team_history", ["team_id"], teams, "core.dim_team", ["team_id"]),
        check_fk(pa, "core.fact_plate_appearance", ["game_pk"], games, "core.dim_game", ["game_pk"]),
        check_fk(pa, "core.fact_plate_appearance", ["batter_id"], players, "core.dim_player", ["player_id"]),
        check_fk(pa, "core.fact_plate_appearance", ["pitcher_id"], players, "core.dim_player", ["player_id"]),
        check_fk(pa, "core.fact_plate_appearance", ["batting_team_id"], teams, "core.dim_team", ["team_id"]),
        check_fk(pitch, "core.fact_pitch", ["pitcher_id"], players, "core.dim_player", ["player_id"]),
        check_fk(pitch, "core.fact_pitch", ["batter_id"], players, "core.dim_player", ["player_id"]),
        check_fk(pitch, "core.fact_pitch", ["pitch_type_code"], ptypes, "core.dim_pitch_type", ["pitch_type_code"]),
        check_fk(pitch, "core.fact_pitch", ["game_pk", "at_bat_index"], pa,
                 "core.fact_plate_appearance", ["game_pk", "at_bat_index"]),
        # CHECK constraints
        check_range(pa, "core.fact_plate_appearance", "outs_before", 0, 2),
        check_allowed(pa, "core.fact_plate_appearance", "half_inning", {"top", "bottom"}),
        check_allowed(players, "core.dim_player", "bats", {"L", "R", "S"}),
        check_allowed(players, "core.dim_player", "throws", {"L", "R", "S"}),
        count_check("core.dim_game", "home_ne_away",
                    (games["home_team_id"] == games["away_team_id"]).sum(), BLOCKING),
        count_check("core.player_team_history", "valid_to_ge_valid_from",
                    (hist["valid_to"].notna() & (pd.to_datetime(hist["valid_to"])
                                                 < pd.to_datetime(hist["valid_from"]))).sum(), BLOCKING),
        count_check("core.player_team_history", "one_current_row_per_player_team",
                    hist[hist["is_current"].astype(bool)].duplicated(["player_id", "team_id"]).sum(), BLOCKING),
    ]
    for r in PITCH_RANGE_RULES:
        res.append(check_range(pitch, "core.fact_pitch", r.column, r.lo, r.hi))

    # Completeness (warnings): tracking gaps are normal, but a spike is worth seeing.
    thrown = ~pitch["pitch_type_code"].isin(["AB", "AS"])   # automatic calls have no tracking data
    res += [
        check_null_rate(pitch, "core.fact_pitch", "release_speed", 0.02, mask=thrown),
        check_null_rate(pitch, "core.fact_pitch", "release_spin_rate", 0.05, mask=thrown),
        check_null_rate(pitch, "core.fact_pitch", "plate_x", 0.02, mask=thrown),
        check_null_rate(pitch, "core.fact_pitch", "launch_speed", 0.10,
                        mask=pitch["description"].eq("hit_into_play")),
        check_null_rate(pa, "core.fact_plate_appearance", "event_type", 0.0),
        check_null_rate(players, "core.dim_player", "bbref_id", 0.10),
        check_null_rate(venues, "core.dim_venue", "roof_type", 0.0),
    ]
    return res


def blocking_failures(results: Iterable[CheckResult]) -> list[CheckResult]:
    return [r for r in results if r.severity == BLOCKING and not r.passed]


def results_frame(results: Iterable[CheckResult]) -> pd.DataFrame:
    return pd.DataFrame([{
        "table_name": r.table_name, "check_name": r.check_name, "severity": r.severity,
        "passed": r.passed, "failing_rows": r.failing_rows, "detail": r.detail,
    } for r in results])
