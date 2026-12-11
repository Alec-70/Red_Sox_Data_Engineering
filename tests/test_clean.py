from datetime import date

import numpy as np
import pandas as pd
import pytest

from redsox_pipeline import clean as K
from redsox_pipeline import quality as Q


# ---------------------------------------------------------------------------
# runners_before encoding
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bases, expected", [
    ((None, None, None), "0"),
    ((123, None, None), "1"),
    ((None, 123, None), "2"),
    ((None, None, 123), "3"),
    ((1, None, 3), "1_3"),
    ((1, 2, None), "1_2"),
    ((1, 2, 3), "1_2_3"),
    ((np.nan, 5.0, np.nan), "2"),       # Statcast float ids with NaN
    ((pd.NA, pd.NA, 7), "3"),           # nullable Int64
    ((True, False, True), "1_3"),
])
def test_encode_runners(bases, expected):
    assert K.encode_runners(*bases) == expected


# ---------------------------------------------------------------------------
# Plate appearances: outs / runners / half-inning derivation
# ---------------------------------------------------------------------------
def test_plate_appearance_derived_fields(feed):
    pa = K.build_plate_appearances(feed).set_index("at_bat_index")
    assert list(pa["outs_before"]) == [0, 0, 0, 2, 0, 0, 1, 2, 0, 0]
    assert list(pa["runners_before"]) == ["0", "1", "1_2", "3", "0", "0", "0", "0", "2", "1_3"]
    assert list(pa["half_inning"].unique()) == ["top", "bottom"]
    # top -> away team bats, bottom -> home team bats
    assert set(pa.loc[pa.half_inning == "top", "batting_team_id"]) == {147}
    assert set(pa.loc[pa.half_inning == "bottom", "batting_team_id"]) == {111}
    # pitch_count counts thrown pitches only (automatic balls excluded)
    assert pa.loc[7, "pitch_count"] == 3
    assert pa.loc[4, "rbi"] == 1
    assert pa["outs_before"].between(0, 2).all()


def test_no_automatic_runner_before_2020(feed):
    feed["gameData"]["game"]["season"] = "2019"
    pa = K.build_plate_appearances(feed).set_index("at_bat_index")
    assert pa.loc[8, "runners_before"] == "0"


def test_no_automatic_runner_in_postseason(feed):
    feed["gameData"]["game"]["type"] = "P"
    pa = K.build_plate_appearances(feed).set_index("at_bat_index")
    assert pa.loc[8, "runners_before"] == "0"


# ---------------------------------------------------------------------------
# at_bat_number (Statcast, 1-based) <-> atBatIndex (feed, 0-based)
# ---------------------------------------------------------------------------
def test_statcast_at_bat_number_maps_to_zero_based_index():
    s = pd.Series([1, 2, 96])
    assert K.statcast_to_at_bat_index(s).tolist() == [0, 1, 95]
    assert K.AT_BAT_NUMBER_OFFSET == 1


def test_alignment_puts_every_pitch_in_pa_with_same_batter(feed, statcast_for_feed):
    pa = K.build_plate_appearances(feed)
    pitch, _ = K.build_fact_pitch(statcast_for_feed, [999001], run_id=1)
    kept, orphans = K.split_orphan_pitches(pitch, pa)
    assert len(orphans) == 0 and len(kept) == 30
    assert Q.check_pitch_batter_alignment(kept, pa).passed


def test_alignment_check_detects_wrong_offset(feed, statcast_for_feed):
    pa = K.build_plate_appearances(feed)
    pitch, _ = K.build_fact_pitch(statcast_for_feed, [999001], run_id=1)
    shifted = pitch.assign(at_bat_index=pitch["at_bat_index"] + 1)   # pretend we used offset 0
    res = Q.check_pitch_batter_alignment(shifted, pa)
    assert not res.passed and res.severity == Q.BLOCKING


def test_orphan_pitches_are_split_out(feed, statcast_for_feed):
    pa = K.build_plate_appearances(feed)
    extra = statcast_for_feed.iloc[[0]].assign(at_bat_number=50)
    pitch, _ = K.build_fact_pitch(pd.concat([statcast_for_feed, extra]), [999001], run_id=1)
    kept, orphans = K.split_orphan_pitches(pitch, pa)
    assert len(orphans) == 1 and orphans.iloc[0]["at_bat_index"] == 49


def test_statcast_first_pitch_runners_uses_first_row_not_first_non_null():
    sc = pd.DataFrame({
        "game_pk": [1, 1], "at_bat_number": [1, 1], "pitch_number": [1, 2],
        "on_1b": [np.nan, np.nan], "on_2b": [10.0, np.nan], "on_3b": [np.nan, 10.0],  # steal of 3rd mid-PA
    })
    out = K.statcast_first_pitch_runners(sc)
    assert out["statcast_runners"].tolist() == ["2"]


# ---------------------------------------------------------------------------
# Pitch types
# ---------------------------------------------------------------------------
def test_map_pitch_types():
    codes = pd.Series(["FF", "sl", None, "XX", np.nan, None, None])
    desc = pd.Series(["ball", "foul", "automatic_ball", "ball", "ball", "called_strike", "automatic_strike"])
    assert K.map_pitch_types(codes, desc).tolist() == ["FF", "SL", "AB", "UN", "UN", "UN", "AS"]


def test_dim_pitch_type_covers_placeholders():
    dim = K.build_dim_pitch_type()
    assert {"UN", "AB", "AS"} <= set(dim["pitch_type_code"])
    assert dim["pitch_type_code"].is_unique
    assert dim.notna().all().all()


# ---------------------------------------------------------------------------
# CHECK-constraint filtering
# ---------------------------------------------------------------------------
def test_range_rules_release_speed_nulls_value_but_keeps_row():
    df = pd.DataFrame({"release_speed": [29.9, 30.0, 110.0, 110.1, None],
                       "balls": [0, 0, 0, 0, 0], "strikes": [0, 0, 0, 0, 0]})
    out, viol = K.apply_range_rules(df)
    assert len(out) == 5
    assert out["release_speed"].isna().tolist() == [True, False, False, True, True]
    assert set(viol["column"]) == {"release_speed"} and len(viol) == 2
    assert (viol["action"] == "null").all()


def test_range_rules_drop_rows_with_invalid_count():
    df = pd.DataFrame({"release_speed": [90.0] * 4, "balls": [3, 4, 0, None], "strikes": [2, 0, 3, 0]})
    out, viol = K.apply_range_rules(df)
    assert out.index.tolist() == [0]
    assert set(viol["column"]) == {"balls", "strikes"}


def test_build_fact_pitch_types_rounding_and_constraints(statcast_for_feed):
    sc = statcast_for_feed.copy()
    sc.loc[0, "release_speed"] = 12.0     # violates CHECK -> nulled
    sc.loc[1, "balls"] = 5                # violates CHECK -> dropped
    sc.loc[2, "pitch_type"] = None        # unknown -> 'UN'
    sc = pd.concat([sc, sc.iloc[[3]]])    # duplicate PK -> deduplicated
    pitch, rep = K.build_fact_pitch(sc, [999001], run_id=7)
    assert list(pitch.columns) == K.TABLE_COLUMNS["core.fact_pitch"]
    assert len(pitch) == 29 and rep.duplicate_rows == 1
    assert pitch["release_speed"].dropna().between(30, 110).all()
    assert pitch["balls"].between(0, 3).all() and pitch["strikes"].between(0, 2).all()
    assert pitch["pitch_type_code"].notna().all() and rep.unknown_pitch_type_rows == 1
    assert pitch["release_extension"].iloc[5] == 6.46      # NUMERIC(4,2)
    assert pitch["release_speed"].iloc[5] == 95.0          # NUMERIC(4,1)
    assert pitch["release_spin_rate"].dtype == "Int64"
    assert (pitch["loaded_run_id"] == 7).all()
    checks = [Q.check_range(pitch, "core.fact_pitch", r.column, r.lo, r.hi) for r in K.PITCH_RANGE_RULES]
    assert all(c.passed for c in checks)


def test_build_fact_pitch_filters_to_requested_games(statcast_for_feed):
    other = statcast_for_feed.assign(game_pk=123)
    pitch, rep = K.build_fact_pitch(pd.concat([statcast_for_feed, other]), [999001], run_id=1)
    assert set(pitch["game_pk"]) == {999001} and rep.rows_outside_games == 30


# ---------------------------------------------------------------------------
# Schedule: Final filter, postponements, doubleheaders, suspended games
# ---------------------------------------------------------------------------
def _sched_game(pk, official, utc, coded, detailed, dh="N", num=1, gtype="R"):
    return {"gamePk": pk, "officialDate": official, "gameDate": utc, "gameType": gtype,
            "status": {"abstractGameState": "Final", "codedGameState": coded, "detailedState": detailed},
            "doubleHeader": dh, "gameNumber": num,
            "teams": {"home": {"team": {"id": 111}}, "away": {"team": {"id": 110}}}, "venue": {"id": 3}}


def test_select_final_games_handles_postponed_doubleheader_and_suspended():
    payload = {"dates": [
        {"games": [_sched_game(1, "2025-05-24", "2025-05-23T23:10:00Z", "D", "Postponed")]},
        {"games": [_sched_game(1, "2025-05-24", "2025-05-24T17:05:00Z", "F", "Final", "S", 1),
                   _sched_game(2, "2025-05-24", "2025-05-24T22:35:00Z", "F", "Final", "S", 2)]},
        {"games": [_sched_game(3, "2025-07-01", "2025-07-01T23:10:00Z", "F", "Final")]},  # suspended
        {"games": [_sched_game(3, "2025-07-01", "2025-07-02T18:30:00Z", "F", "Final")]},  # resumed
        {"games": [_sched_game(4, "2025-07-03", "2025-07-03T23:10:00Z", "C", "Cancelled")]},
        {"games": [_sched_game(5, "2025-09-30", "2025-09-30T23:10:00Z", "F", "Final", gtype="F")]},
    ]}
    final, excluded = K.select_final_games(K.parse_schedule(payload))
    assert final["game_pk"].tolist() == [1, 2, 3]
    assert final["game_pk"].is_unique
    assert set(excluded["reason"]) == {"status_Postponed", "duplicate_entry_same_game_pk",
                                       "status_Cancelled", "not_regular_season"}


def test_select_final_games_window_uses_official_date():
    payload = {"dates": [{"games": [
        _sched_game(1, "2025-05-18", "2025-05-18T17:00:00Z", "F", "Final"),
        _sched_game(2, "2025-05-19", "2025-05-20T02:00:00Z", "F", "Final"),   # late game: UTC next day
        _sched_game(3, "2025-05-26", "2025-05-26T17:00:00Z", "F", "Final"),
    ]}]}
    final, _ = K.select_final_games(K.parse_schedule(payload), date(2025, 5, 19), date(2025, 5, 25))
    assert final["game_pk"].tolist() == [2]


# ---------------------------------------------------------------------------
# Chadwick id mapping
# ---------------------------------------------------------------------------
def test_attach_chadwick_ids_keeps_unmatched_and_nulls_duplicates():
    players = pd.DataFrame({"player_id": [1, 2, 3, 4], "full_name": list("abcd")})
    ch = pd.DataFrame({
        "key_mlbam": [1, 2, 3, -1],
        "key_fangraphs": [100, -1, 100, 5],     # -1 = no id; 100 shared by two players
        "key_bbref": ["aaa01", "bbb01", "", "zzz"],
        "key_retro": ["a001", None, "c001", "z"],
    })
    out, rep = K.attach_chadwick_ids(players, ch)
    out = out.set_index("player_id")
    assert len(out) == 4                                   # nobody dropped
    assert rep.unmatched_player_ids == [4]
    assert out.loc[4, ["fangraphs_id", "bbref_id", "retro_id"]].isna().all()
    assert pd.isna(out.loc[2, "fangraphs_id"])             # -1 -> NULL
    assert pd.isna(out.loc[1, "fangraphs_id"]) and pd.isna(out.loc[3, "fangraphs_id"])  # duplicate -> NULL
    assert rep.duplicate_ids_nulled == {"fangraphs_id": 2}
    assert out.loc[1, "bbref_id"] == "aaa01" and pd.isna(out.loc[3, "bbref_id"])


# ---------------------------------------------------------------------------
# Games / venues
# ---------------------------------------------------------------------------
def test_build_dim_game_and_venue(feed):
    g = K.build_dim_game({999001: feed}).iloc[0]
    assert g["game_date"] == date(2025, 5, 23) and g["innings_played"] == 10
    assert (g["home_team_id"], g["away_team_id"], g["home_score"]) == (111, 147, 1)
    v = K.build_dim_venue({999001: feed, 999002: feed})
    assert len(v) == 1 and v.iloc[0]["roof_type"] == "Open"
