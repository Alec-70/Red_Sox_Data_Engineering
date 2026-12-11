"""Database integration tests (idempotent upsert + transactional rollback).

Skipped unless REDSOX_TEST_DATABASE_URL points at a disposable PostgreSQL database,
e.g. postgresql+psycopg://postgres@localhost:5544/redsox_test . The database is
created if missing and its schemas are dropped/recreated by the test.
"""
from __future__ import annotations

import os
from datetime import date

import pandas as pd
import pytest

from redsox_pipeline import clean as K
from redsox_pipeline import load as L
from redsox_pipeline.config import PROJECT_ROOT

URL = os.getenv("REDSOX_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="REDSOX_TEST_DATABASE_URL not set")


@pytest.fixture
def engine():
    L.ensure_database(URL)
    eng = L.get_engine(URL)
    with eng.begin() as conn:
        for s in ("mart", "biomech", "ml", "core", "raw", "etl"):
            conn.exec_driver_sql(f"DROP SCHEMA IF EXISTS {s} CASCADE")
    assert L.ensure_schema(eng, PROJECT_ROOT / "sql" / "schema.sql").startswith("schema created")
    assert "skipped" in L.ensure_schema(eng, PROJECT_ROOT / "sql" / "schema.sql")   # safe to re-run
    yield eng
    eng.dispose()


@pytest.fixture
def frames(feed, statcast_for_feed):
    pa = K.build_fact_plate_appearance({999001: feed})
    pitch, _ = K.build_fact_pitch(statcast_for_feed, [999001], run_id=None)
    pids = sorted(set(pa.batter_id) | set(pa.pitcher_id) | set(pitch.batter_id) | set(pitch.pitcher_id))
    players = pd.DataFrame({"player_id": pids, "full_name": [f"p{p}" for p in pids], "birth_date": None,
                            "bats": "R", "throws": "R", "primary_position": "P", "mlb_debut_date": None,
                            "fangraphs_id": None, "bbref_id": None, "retro_id": None})
    snaps = pd.concat([
        K.roster_snapshot_rows(date(2025, 5, 1), {"roster": [
            {"person": {"id": 3001}, "jerseyNumber": "1", "status": {"description": "Active"}}]}, 111),
        K.roster_snapshot_rows(date(2025, 5, 2), {"roster": [
            {"person": {"id": 3001}, "jerseyNumber": "1", "status": {"description": "Injured 10-Day"}}]}, 111),
    ])
    return {
        "core.dim_team": pd.DataFrame({"team_id": [111, 147], "abbreviation": ["BOS", "NYY"],
                                       "team_name": ["Boston Red Sox", "New York Yankees"],
                                       "league": "AL", "division": "AL East"}),
        "core.dim_venue": K.build_dim_venue({999001: feed}),
        "core.dim_pitch_type": K.build_dim_pitch_type(),
        "core.dim_player": K.build_dim_player(players, pd.Timestamp("2025-06-01", tz="UTC")),
        "core.dim_game": K.build_dim_game({999001: feed}),
        "core.player_team_history": K.build_scd2_history(snaps),
        "core.fact_plate_appearance": pa,
        "core.fact_pitch": pitch,
    }


def _counts(engine):
    return {t: L.count_db_rows(engine, t) for t in L.LOAD_ORDER}


def test_reload_is_idempotent(engine, frames):
    first = L.load_core_tables(engine, frames, 111, 2025)
    counts = _counts(engine)
    assert counts["core.fact_pitch"] == 30 and counts["core.player_team_history"] == 2
    assert L.rows_loaded(first) == sum(len(df) for df in frames.values())
    second = L.load_core_tables(engine, frames, 111, 2025)
    assert L.rows_loaded(second) == 0
    assert _counts(engine) == counts


def test_changed_row_is_updated_not_duplicated(engine, frames):
    L.load_core_tables(engine, frames, 111, 2025)
    frames["core.dim_team"].loc[0, "team_name"] = "Red Sox (renamed)"
    stats = L.load_core_tables(engine, frames, 111, 2025)
    assert stats["core.dim_team"] == {"inserted": 0, "updated": 1}
    assert L.count_db_rows(engine, "core.dim_team") == 2


def test_failed_load_rolls_back_everything(engine, frames):
    L.load_core_tables(engine, frames, 111, 2025)
    counts = _counts(engine)
    frames["core.dim_team"].loc[0, "team_name"] = "should be rolled back"
    frames["core.fact_pitch"].loc[0, "pitcher_id"] = 123456789          # FK violation
    with pytest.raises(Exception):
        L.load_core_tables(engine, frames, 111, 2025)
    assert _counts(engine) == counts
    with engine.connect() as conn:
        assert conn.exec_driver_sql(
            "SELECT team_name FROM core.dim_team WHERE team_id = 111").scalar() == "Boston Red Sox"


def test_scd2_sync_replaces_stale_versions(engine, frames):
    L.load_core_tables(engine, frames, 111, 2025)
    # a later snapshot shows the player was never injured: history collapses to one row
    hist = K.build_scd2_history(K.roster_snapshot_rows(date(2025, 5, 1), {"roster": [
        {"person": {"id": 3001}, "jerseyNumber": "1", "status": {"description": "Active"}}]}, 111))
    frames["core.player_team_history"] = hist
    stats = L.load_core_tables(engine, frames, 111, 2025)["core.player_team_history"]
    assert stats == {"inserted": 0, "updated": 1, "deleted": 1}
    assert L.count_db_rows(engine, "core.player_team_history") == 1


def test_ml_model_version_and_prediction_sync_are_idempotent(engine, frames):
    from redsox_pipeline.ml import persist as P
    L.load_core_tables(engine, frames, 111, 2025)
    window = (date(2025, 3, 27), date(2025, 8, 31))
    mv = P.upsert_model_version(engine, "whiff_logit", "test.0", "t", window, {"C": 0.1}, {"auc": 0.7})
    assert P.upsert_model_version(engine, "whiff_logit", "test.0", "t", window, {"C": 0.1}, {"auc": 0.8}) == mv
    preds = frames["core.fact_pitch"][["game_pk", "at_bat_index", "pitch_number"]].assign(predicted_value=0.25)
    assert P.sync_predictions(engine, mv, preds) == {"inserted": 30, "updated": 0, "deleted": 0}
    assert P.sync_predictions(engine, mv, preds) == {"inserted": 0, "updated": 0, "deleted": 0}
    changed = preds.iloc[:20].assign(predicted_value=lambda d: d["predicted_value"] + 0.1)
    assert P.sync_predictions(engine, mv, changed) == {"inserted": 0, "updated": 20, "deleted": 10}
    assert P.count_predictions(engine, mv) == 20
