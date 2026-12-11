"""Shared fixtures: a tiny synthetic game feed that exercises half-inning
transitions, base-state carry-over and an extra-inning automatic runner."""
from __future__ import annotations

import pandas as pd
import pytest

HOME, AWAY = 111, 147


def _play(idx, inning, half, batter, pitcher, outs_after, post=(None, None, None),
          event="field_out", rbi=0, n_pitches=3, auto_balls=0):
    events = [{"isPitch": True, "type": "pitch", "pitchNumber": i + 1} for i in range(n_pitches)]
    events += [{"isPitch": False, "type": "no_pitch", "pitchNumber": n_pitches + i + 1}
               for i in range(auto_balls)]
    events.append({"isPitch": False, "type": "action", "details": {"eventType": "mound_visit"}})
    on = {}
    for key, pid in zip(("postOnFirst", "postOnSecond", "postOnThird"), post):
        if pid:
            on[key] = {"id": pid}
    return {
        "atBatIndex": idx,
        "about": {"inning": inning, "halfInning": half, "isComplete": True},
        "result": {"eventType": event, "rbi": rbi},
        "count": {"outs": outs_after},
        "matchup": {"batter": {"id": batter}, "pitcher": {"id": pitcher}, **on},
        "playEvents": events,
    }


@pytest.fixture
def feed() -> dict:
    plays = [
        # top 1: single, walk (runners 1_2), double play, groundout
        _play(0, 1, "top", 1001, 2001, 0, (1001, None, None), "single"),
        _play(1, 1, "top", 1002, 2001, 0, (1002, 1001, None), "walk"),
        _play(2, 1, "top", 1003, 2001, 2, (None, None, 1001), "grounded_into_double_play"),
        _play(3, 1, "top", 1004, 2001, 3, (None, None, None), "field_out"),
        # bottom 1: home run, strikeout x3
        _play(4, 1, "bottom", 3001, 4001, 0, (None, None, None), "home_run", rbi=1),
        _play(5, 1, "bottom", 3002, 4001, 1, event="strikeout"),
        _play(6, 1, "bottom", 3003, 4001, 2, event="strikeout"),
        _play(7, 1, "bottom", 3004, 4001, 3, event="strikeout", auto_balls=1),
        # top 10: automatic runner on 2nd, batter singles -> 1_3
        _play(8, 10, "top", 1005, 2002, 0, (1005, None, 1099), "single"),
        _play(9, 10, "top", 1006, 2002, 3, event="grounded_into_triple_play"),
    ]
    return {
        "gamePk": 999001,
        "gameData": {
            "game": {"pk": 999001, "type": "R", "season": "2025"},
            "datetime": {"officialDate": "2025-05-23"},
            "status": {"detailedState": "Final"},
            "teams": {"home": {"id": HOME}, "away": {"id": AWAY}},
            "venue": {"id": 3, "name": "Fenway Park", "location": {"city": "Boston"},
                      "fieldInfo": {"roofType": "Open"}},
            "players": {},
        },
        "liveData": {
            "plays": {"allPlays": plays},
            "linescore": {"teams": {"home": {"runs": 1}, "away": {"runs": 0}},
                          "innings": [{}] * 10},
        },
    }


@pytest.fixture
def statcast_for_feed() -> pd.DataFrame:
    """Statcast rows matching the fixture feed: at_bat_number is 1-based."""
    rows = []
    batters = {1: 1001, 2: 1002, 3: 1003, 4: 1004, 5: 3001, 6: 3002, 7: 3003, 8: 3004, 9: 1005, 10: 1006}
    for abn, bat in batters.items():
        for pn in (1, 2, 3):
            rows.append({"game_pk": 999001, "game_type": "R", "at_bat_number": abn, "pitch_number": pn,
                         "batter": bat, "pitcher": 2001, "pitch_type": "FF", "description": "ball",
                         "balls": pn - 1, "strikes": 0, "release_speed": 95.04,
                         "release_spin_rate": 2300.4, "spin_axis": 210.0, "release_extension": 6.456,
                         "release_pos_x": -1.234, "release_pos_z": 5.678, "pfx_x": -0.5, "pfx_z": 1.2,
                         "plate_x": 0.1, "plate_z": 2.5, "sz_top": 3.4, "sz_bot": 1.6, "zone": 5,
                         "launch_speed": None, "launch_angle": None, "hit_distance_sc": None,
                         "bb_type": None, "on_1b": None, "on_2b": None, "on_3b": None})
    return pd.DataFrame(rows)
