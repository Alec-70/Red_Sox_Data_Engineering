import numpy as np
import pandas as pd
import pytest

from redsox_pipeline.ml import factors as FA
from redsox_pipeline.ml import validation as V


@pytest.fixture
def calibrated():
    rng = np.random.default_rng(42)
    p = rng.uniform(0.02, 0.9, 20000)
    y = (rng.random(20000) < p).astype(int)
    return y, p


def test_psi_identical_is_near_zero_and_shift_is_large():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert V.psi(a, rng.normal(0, 1, 5000))[0] < 0.02
    v, table = V.psi(a, rng.normal(1.0, 1, 5000))
    assert v > 0.25 and V.psi_band(v) == "significant shift"
    assert table["expected_pct"].sum() == pytest.approx(1.0, abs=1e-3)


def test_ks_and_metrics_on_perfect_and_random_scores():
    y = np.array([0, 0, 1, 1])
    assert V.ks_statistic(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    m = V.classification_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["auc"] == 1.0 and m["base_rate"] == 0.5


def test_calibration_slope_and_hl_on_calibrated_scores(calibrated):
    y, p = calibrated
    c = V.calibration_slope_intercept(y, p)
    assert 0.9 < c["slope"] < 1.1 and abs(c["intercept"]) < 0.1
    assert V.hosmer_lemeshow(y, p)["p_value"] > 0.01


def test_calibration_detects_overconfidence(calibrated):
    y, p = calibrated
    logit = np.log(p / (1 - p)) * 2.0                      # overconfident scores
    c = V.calibration_slope_intercept(y, 1 / (1 + np.exp(-logit)))
    assert c["slope"] < 0.6


def test_bootstrap_ci_contains_point(calibrated):
    y, p = calibrated
    pt, lo, hi = V.bootstrap_ci(y[:3000], p[:3000], n_boot=200, seed=1)
    assert lo < pt < hi


def test_precision_threshold_meets_target(calibrated):
    y, p = calibrated
    r = V.precision_threshold(y, p, 0.6)
    assert r["precision"] >= 0.6 and 0 < r["flagged_share"] < 1


def test_woe_iv_sign_and_strength():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, 10000)
    y = (rng.random(10000) < 1 / (1 + np.exp(-(x * 1.5 - 1)))).astype(int)
    table, iv = FA.woe_iv(pd.Series(x), pd.Series(y))
    assert table["woe"].iloc[-1] > 0 > table["woe"].iloc[0]       # high x -> more events -> positive WoE
    assert iv > 0.3 and FA.iv_strength(iv) in {"strong", "suspicious (check leakage)"}
    _, iv_noise = FA.woe_iv(pd.Series(x), pd.Series(rng.integers(0, 2, 10000)))
    assert iv_noise < 0.02


def test_vif_flags_collinear_columns():
    rng = np.random.default_rng(5)
    a = rng.normal(0, 1, 2000)
    df = pd.DataFrame({"a": a, "b": a + rng.normal(0, 0.1, 2000), "c": rng.normal(0, 1, 2000)})
    t = FA.vif_table(df, ["a", "b", "c"]).set_index("feature")["vif"]
    assert t["a"] > 10 and t["b"] > 10 and t["c"] < 1.5


def test_check_suite_separates_blocking_and_warning():
    s = V.CheckSuite()
    s.add("x", V.BLOCKING, True)
    s.add("y", V.WARNING, False)
    s.add("z", V.BLOCKING, False)
    assert [c.name for c in s.blocking_failures()] == ["z"]
    assert s.frame()["check"].tolist() == ["blocking:x", "warning:y", "blocking:z"]
