from datetime import date

import numpy as np
import pandas as pd

from redsox_pipeline import clean as K


def _snap(d, rows):
    return pd.DataFrame([{"snapshot_date": d, "player_id": p, "team_id": 111,
                          "roster_status": s, "jersey_number": j} for p, s, j in rows])


D1, D2, D3, D4 = date(2025, 5, 1), date(2025, 5, 2), date(2025, 5, 3), date(2025, 5, 4)


def test_unchanged_player_has_single_open_row():
    snaps = pd.concat([_snap(d, [(1, "Active", "10")]) for d in (D1, D2, D3)])
    h = K.build_scd2_history(snaps)
    assert len(h) == 1
    r = h.iloc[0]
    assert r["valid_from"] == D1 and r["valid_to"] is None and bool(r["is_current"])


def test_status_change_closes_previous_version():
    snaps = pd.concat([_snap(D1, [(1, "Active", "10")]), _snap(D2, [(1, "Active", "10")]),
                       _snap(D3, [(1, "Injured 10-Day", "10")])])
    h = K.build_scd2_history(snaps)
    assert h[["roster_status", "valid_from", "valid_to", "is_current"]].values.tolist() == [
        ["Active", D1, D2, False],
        ["Injured 10-Day", D3, None, True],
    ]


def test_jersey_change_creates_new_version():
    snaps = pd.concat([_snap(D1, [(1, "Active", "10")]), _snap(D2, [(1, "Active", "99")])])
    assert len(K.build_scd2_history(snaps)) == 2


def test_player_leaving_and_returning():
    snaps = pd.concat([_snap(D1, [(1, "Active", "10"), (2, "Active", "5")]),
                       _snap(D2, [(2, "Active", "5")]),                 # player 1 DFA'd
                       _snap(D3, [(2, "Active", "5")]),
                       _snap(D4, [(1, "Active", "10"), (2, "Active", "5")])])  # re-signed
    h = K.build_scd2_history(snaps)
    p1 = h[h.player_id == 1]
    assert p1[["valid_from", "valid_to", "is_current"]].values.tolist() == [
        [D1, D1, False], [D4, None, True]]
    p2 = h[h.player_id == 2]
    assert len(p2) == 1 and bool(p2.iloc[0]["is_current"])


def test_player_gone_at_last_snapshot_has_no_current_row():
    snaps = pd.concat([_snap(D1, [(1, "Active", "10")]), _snap(D2, [])])
    snaps = pd.concat([snaps, _snap(D2, [(2, "Active", "1")])])
    h = K.build_scd2_history(snaps)
    p1 = h[h.player_id == 1].iloc[0]
    assert p1["valid_to"] == D1 and not bool(p1["is_current"])


def test_missing_jersey_does_not_create_spurious_versions():
    snaps = pd.concat([_snap(d, [(1, "Reassigned to Minors", None)]) for d in (D1, D2, D3)])
    snaps.loc[snaps.index[1], "jersey_number"] = np.nan
    h = K.build_scd2_history(snaps)
    assert len(h) == 1


def test_invariants_hold_on_random_history():
    rng = np.random.default_rng(0)
    statuses = ["Active", "Injured 10-Day", "Reassigned to Minors"]
    dates = pd.date_range("2025-04-01", periods=30).date
    frames = []
    for d in dates:
        rows = [(p, statuses[rng.integers(0, 3)], str(p)) for p in range(1, 11) if rng.random() > 0.2]
        frames.append(_snap(d, rows))
    h = K.build_scd2_history(pd.concat(frames))
    # valid_to >= valid_from, at most one current row per player, no overlapping versions
    closed = h[h.valid_to.notna()]
    assert (pd.to_datetime(closed.valid_to) >= pd.to_datetime(closed.valid_from)).all()
    assert not h[h.is_current].duplicated(["player_id", "team_id"]).any()
    for _, g in h.groupby("player_id"):
        g = g.sort_values("valid_from")
        ends = pd.to_datetime(g.valid_to.fillna(date(2100, 1, 1))).tolist()
        starts = pd.to_datetime(g.valid_from).tolist()
        assert all(starts[i + 1] > ends[i] for i in range(len(g) - 1))
    # current rows are exactly the players present in the last snapshot
    last = frames[-1]
    assert set(h[h.is_current].player_id) == set(last.player_id)
