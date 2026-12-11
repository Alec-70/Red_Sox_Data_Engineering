from datetime import date

import pandas as pd

from redsox_pipeline import clean as K
from redsox_pipeline import collect as C
from redsox_pipeline import load as L
from redsox_pipeline import quality as Q
from redsox_pipeline.config import PROJECT_ROOT


def test_pk_unique_check_flags_duplicates():
    df = pd.DataFrame({"game_pk": [1, 1, 2], "at_bat_index": [0, 0, 0]})
    r = Q.check_pk_unique(df, "core.fact_plate_appearance", ["game_pk", "at_bat_index"])
    assert not r.passed and r.failing_rows == 2 and r.check_name == "blocking:pk_unique"


def test_fk_check_composite_key():
    child = pd.DataFrame({"game_pk": [1, 1, 2], "at_bat_index": [0, 1, 0]})
    parent = pd.DataFrame({"game_pk": [1, 1], "at_bat_index": [0, 1]})
    r = Q.check_fk(child, "core.fact_pitch", ["game_pk", "at_bat_index"],
                   parent, "core.fact_plate_appearance", ["game_pk", "at_bat_index"])
    assert not r.passed and r.failing_rows == 1


def test_null_rate_is_warning():
    df = pd.DataFrame({"x": [1, None, None, 4]})
    r = Q.check_null_rate(df, "t", "x", 0.25)
    assert r.severity == Q.WARNING and not r.passed and r.failing_rows == 2


def test_pitch_count_reconciliation():
    pitches = pd.DataFrame({"game_pk": [1, 1, 1, 2, 2]})
    feed = pd.DataFrame({"game_pk": [1, 2], "feed_pitch_events": [3, 3]})
    r = Q.check_pitch_count_reconciliation(pitches, feed)
    assert r.severity == Q.WARNING and r.failing_rows == 1 and "2: feed=3 statcast=2" in r.detail


def test_core_checks_pass_on_fixture(feed, statcast_for_feed):
    pa = K.build_fact_plate_appearance({999001: feed})
    pitch, _ = K.build_fact_pitch(statcast_for_feed, [999001], run_id=1)
    pids = set(pa.batter_id) | set(pa.pitcher_id) | set(pitch.pitcher_id) | set(pitch.batter_id)
    players = pd.DataFrame({"player_id": sorted(pids), "full_name": "x", "birth_date": None,
                            "bats": "R", "throws": "R", "primary_position": "P", "mlb_debut_date": None,
                            "fangraphs_id": None, "bbref_id": "b", "retro_id": None})
    hist = K.build_scd2_history(K.roster_snapshot_rows(date(2025, 5, 1), {"roster": [
        {"person": {"id": 3001}, "jerseyNumber": "1", "status": {"description": "Active"}}]}, 111))
    frames = {
        "core.dim_team": pd.DataFrame({"team_id": [111, 147], "abbreviation": ["BOS", "NYY"],
                                       "team_name": ["a", "b"], "league": None, "division": None}),
        "core.dim_venue": K.build_dim_venue({999001: feed}),
        "core.dim_pitch_type": K.build_dim_pitch_type(),
        "core.dim_player": K.build_dim_player(players, pd.Timestamp("2025-01-01", tz="UTC")),
        "core.dim_game": K.build_dim_game({999001: feed}),
        "core.player_team_history": hist,
        "core.fact_plate_appearance": pa,
        "core.fact_pitch": pitch,
    }
    results = Q.run_core_checks(frames)
    assert Q.blocking_failures(results) == []
    # break an FK and the suite must block
    frames["core.fact_pitch"] = pitch.assign(pitcher_id=pitch["pitcher_id"] + 900000)
    failed = {r.check for r in Q.blocking_failures(Q.run_core_checks(frames))}
    assert "fk:pitcher_id->core.dim_player" in failed


def test_schema_objects_parsed_from_schema_sql():
    sql = (PROJECT_ROOT / "sql" / "schema.sql").read_text(encoding="utf-8")
    objs = L.schema_objects(sql)
    assert "core.fact_pitch" in objs and "mart.pitcher_arsenal_season" in objs
    assert len(objs) == len(set(objs)) == 20


def test_date_chunks_cover_window_without_gaps():
    chunks = C.date_chunks(date(2025, 3, 27), date(2025, 4, 20), 7)
    assert chunks[0][0] == date(2025, 3, 27) and chunks[-1][1] == date(2025, 4, 20)
    for (a0, a1), (b0, _) in zip(chunks, chunks[1:]):
        assert (b0 - a1).days == 1 and (a1 - a0).days <= 6


def test_write_csv_iso_dates_and_column_order(tmp_path):
    df = pd.DataFrame({"b": [date(2025, 5, 1)], "a": [pd.Timestamp("2025-05-01 12:00", tz="UTC")],
                       "c": [None]})
    path = tmp_path / "x.csv"
    L.write_csv(df, path, ["a", "b", "c"])
    text = path.read_text(encoding="utf-8")
    assert text.splitlines() == ["a,b,c", "2025-05-01T12:00:00+00:00,2025-05-01,"]
