from datetime import date

import numpy as np
import pandas as pd
import pytest

from redsox_pipeline.ml import features as F
from redsox_pipeline.ml import model as M


def _pitch(**kw):
    base = dict(game_pk=1, at_bat_index=0, pitch_number=1, pitcher_id=10, batter_id=20,
                pitch_type_code="FF", pitch_family="fastball", balls=0, strikes=0,
                release_speed=95.0, release_spin_rate=2300, release_extension=6.5, release_pos_x=-2.0,
                release_pos_z=5.8, pfx_x=-0.8, pfx_z=1.3, plate_x=0.0, plate_z=2.5, sz_top=3.5, sz_bot=1.5,
                description="foul", game_date=date(2025, 5, 1), p_throws="R", b_bats="R")
    base.update(kw)
    return base


# ---------------------------------------------------------------------------
# labels and scope
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("desc, swing, whiff", [
    ("swinging_strike", True, 1), ("swinging_strike_blocked", True, 1), ("foul_tip", True, 0),
    ("foul", True, 0), ("hit_into_play", True, 0), ("foul_bunt", False, 0), ("missed_bunt", False, 0),
    ("ball", False, 0), ("called_strike", False, 0), ("automatic_ball", False, 0),
])
def test_swing_and_whiff_labels(desc, swing, whiff):
    out = F.add_labels(pd.DataFrame([_pitch(description=desc)]))
    assert bool(out["is_swing"].iloc[0]) is swing and out["whiff"].iloc[0] == whiff


def test_scope_excludes_placeholders_and_other_family():
    df = F.add_labels(pd.DataFrame([_pitch(), _pitch(pitch_type_code="AB"), _pitch(pitch_type_code="EP",
                                                                                   pitch_family="other")]))
    assert F.in_model_scope(df).tolist() == [True, False, False]


def test_whiff_definition_matches_mart():
    assert F.WHIFF_DESCRIPTIONS == {"swinging_strike", "swinging_strike_blocked"}


# ---------------------------------------------------------------------------
# leakage
# ---------------------------------------------------------------------------
def test_model_inputs_contain_no_leakage_columns():
    F.assert_no_leakage(F.model_input_columns())
    assert not set(F.model_input_columns()) & F.LEAKAGE_COLUMNS


def test_assert_no_leakage_raises():
    with pytest.raises(ValueError, match="launch_speed"):
        F.assert_no_leakage(["release_speed", "launch_speed"])


# ---------------------------------------------------------------------------
# geometry / handedness
# ---------------------------------------------------------------------------
def test_arm_side_normalisation_makes_arm_side_positive_for_both_hands():
    df = pd.DataFrame([_pitch(p_throws="R", pfx_x=-0.8, release_pos_x=-2.0),
                       _pitch(p_throws="L", pfx_x=0.8, release_pos_x=2.0)])
    g = F.add_geometry(df)
    assert np.allclose(g["hb_arm_in"], [9.6, 9.6]) and np.allclose(g["release_side_arm"], [2.0, 2.0])
    assert np.allclose(g["ivb_in"], [15.6, 15.6])


def test_switch_hitter_bats_opposite_pitcher_and_inside_sign():
    df = pd.DataFrame([_pitch(b_bats="S", p_throws="R", plate_x=0.5),
                       _pitch(b_bats="S", p_throws="L", plate_x=0.5),
                       _pitch(b_bats="R", p_throws="R", plate_x=-0.5)])
    g = F.add_geometry(df)
    assert g["batter_side"].tolist() == ["L", "R", "R"]
    assert g["same_side"].tolist() == ["opposite", "opposite", "same"]
    # LHB: +x is inside; RHB: -x is inside
    assert g["plate_x_inside"].tolist() == [0.5, -0.5, 0.5]


def test_plate_z_norm_and_count_merge():
    g = F.add_geometry(pd.DataFrame([_pitch(plate_z=1.5), _pitch(plate_z=3.5), _pitch(balls=3, strikes=0),
                                     _pitch(balls=2, strikes=0)]))
    assert g["plate_z_norm"].tolist()[:2] == [0.0, 1.0]
    assert g["count_state"].tolist()[2:] == ["2-0/3-0", "2-0/3-0"]
    assert len(M.COUNT_STATES) == 11 and len(set(M.COUNT_STATES)) == 11 and "3-0" not in M.COUNT_STATES


# ---------------------------------------------------------------------------
# leak-free history features
# ---------------------------------------------------------------------------
def test_fastball_baseline_uses_only_earlier_pitches():
    rows = [_pitch(pitch_number=1, pitch_type_code="FF", release_speed=95.0),
            _pitch(pitch_number=2, pitch_type_code="SL", pitch_family="breaking", release_speed=85.0),
            _pitch(pitch_number=3, pitch_type_code="FF", release_speed=97.0),
            _pitch(pitch_number=4, pitch_type_code="CH", pitch_family="offspeed", release_speed=88.0),
            _pitch(pitch_number=5, pitcher_id=11, pitch_type_code="SL", pitch_family="breaking", release_speed=84.0)]
    df = F.add_geometry(pd.DataFrame(rows))
    out = F.add_fastball_baseline(df, {"velo": 94.0, "ivb": 13.0, "hb": 10.0})
    assert out["fb_velo"].tolist() == [94.0, 95.0, 95.0, 96.0, 94.0]
    assert out["fb_baseline_imputed"].tolist() == [True, False, False, False, True]
    assert out["velo_diff_fb"].tolist() == [1.0, -10.0, 2.0, -8.0, -10.0]


def test_batter_tendency_ignores_same_day_and_future_swings():
    swings = pd.DataFrame({
        "batter_id": [1, 1, 1, 1, 2],
        "game_date": [date(2025, 5, 1), date(2025, 5, 1), date(2025, 5, 2), date(2025, 5, 3), date(2025, 5, 3)],
        "whiff": [1, 1, 0, 1, 0],
    })
    prior = F.BatterPrior(mean=0.25, strength=10.0)
    out = F.add_batter_tendency(swings, prior)
    # day 1: no history -> prior mean; day 2: 2/2 whiffs; day 3: 2 whiffs of 3 swings
    assert np.allclose(out["batter_whiff_rate"], [0.25, 0.25, (2 + 2.5) / 12, (2 + 2.5) / 13, 0.25])


def test_batter_prior_strength_is_positive_and_bounded():
    rng = np.random.default_rng(0)
    rows = []
    for b in range(80):
        rate = rng.beta(12, 38)
        for _ in range(60):
            rows.append({"batter_id": b, "game_date": date(2025, 5, 1), "whiff": int(rng.random() < rate)})
    prior = F.fit_batter_prior(pd.DataFrame(rows), date(2025, 7, 31))
    assert 0.15 < prior.mean < 0.35 and 5 <= prior.strength <= 2000


# ---------------------------------------------------------------------------
# time split
# ---------------------------------------------------------------------------
def test_time_split_assignment_and_integrity():
    df = pd.DataFrame({"game_pk": [1, 2, 3], "whiff": [0, 1, 0],
                       "game_date": [date(2025, 7, 31), date(2025, 8, 1), date(2025, 9, 1)]})
    df["split"] = F.TimeSplit(date(2025, 7, 31), date(2025, 8, 31)).assign(df["game_date"])
    assert df["split"].tolist() == ["train", "valid", "test"]
    assert F.check_split_integrity(df)[0]
    bad = pd.concat([df, df.iloc[[0]].assign(split="valid")])          # same game in two splits
    assert not F.check_split_integrity(bad)[0]


# ---------------------------------------------------------------------------
# model transformers
# ---------------------------------------------------------------------------
def test_family_nested_scaler_zero_outside_family_and_standardised_within():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"pitch_family": rng.choice(["fastball", "breaking"], 400),
                      "a": rng.normal(95, 2, 400), "b": rng.normal(0, 5, 400)})
    sc = M.FamilyNestedScaler({"fastball": ["a"], "breaking": ["a", "b"]}, quadratic={"fastball": ["a"]}).fit(X)
    Z = pd.DataFrame(sc.transform(X), columns=sc.get_feature_names_out())
    assert list(Z.columns) == ["fastball:a", "breaking:a", "breaking:b", "fastball:a^2"]
    fb = X["pitch_family"] == "fastball"
    assert (Z.loc[~fb, ["fastball:a", "fastball:a^2"]] == 0).all().all()
    assert (Z.loc[fb, ["breaking:a", "breaking:b"]] == 0).all().all()
    assert abs(Z.loc[fb, "fastball:a"].mean()) < 1e-9 and abs(Z.loc[fb, "fastball:a"].std(ddof=0) - 1) < 1e-9
    assert abs(Z.loc[fb, "fastball:a^2"].mean()) < 1e-9


def test_quantile_clipper_uses_training_quantiles():
    X = pd.DataFrame({"x": np.arange(1000, dtype=float)})
    c = M.QuantileClipper(0.01, 0.99).fit(X)
    out = c.transform(pd.DataFrame({"x": [-100.0, 500.0, 5000.0]}))
    assert out[0, 0] == pytest.approx(9.99) and out[1, 0] == 500.0 and out[2, 0] == pytest.approx(989.01)


def test_monthly_expanding_folds_never_train_on_future():
    dates = pd.Series(pd.to_datetime(["2025-03-30", "2025-04-15", "2025-05-10", "2025-06-10", "2025-07-10"]))
    folds = M.monthly_expanding_folds(dates)
    assert len(folds) == 3
    for tr, va in folds:
        assert dates.iloc[tr].max() < dates.iloc[va].min()
