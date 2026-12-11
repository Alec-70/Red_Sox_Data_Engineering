"""Model validation: discrimination, calibration, stability, influence, thresholds, checks."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, log_loss,
                             roc_auc_score, roc_curve)

EPS = 1e-6


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def ks_statistic(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def classification_metrics(y, p) -> dict[str, float]:
    y, p = np.asarray(y), np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return {
        "n": int(len(y)), "base_rate": float(y.mean()), "mean_pred": float(p.mean()),
        "auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p)), "brier": float(brier_score_loss(y, p)),
        "ks": ks_statistic(y, p),
    }


def bootstrap_ci(y, p, metric=roc_auc_score, n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float, float]:
    """Percentile bootstrap CI; returns (point, low, high)."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        vals.append(metric(y[idx], p[idx]))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(metric(y, p)), float(lo), float(hi)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def calibration_slope_intercept(y, p) -> dict[str, float]:
    """Slope: Logit(y ~ logit(p)); intercept = calibration-in-the-large (offset model)."""
    y = np.asarray(y, dtype=float)
    lp = _logit(p)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        slope_fit = sm.Logit(y, sm.add_constant(lp)).fit(disp=0)
        citl = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit()
    return {"slope": float(slope_fit.params[1]), "slope_ci_low": float(slope_fit.conf_int()[1][0]),
            "slope_ci_high": float(slope_fit.conf_int()[1][1]), "intercept": float(citl.params[0])}


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["bin"] = pd.qcut(d["p"], q=bins, duplicates="drop")
    g = d.groupby("bin", observed=True).agg(mean_pred=("p", "mean"), observed=("y", "mean"), n=("y", "size"))
    g["se"] = np.sqrt(g["observed"] * (1 - g["observed"]) / g["n"])
    return g.reset_index(drop=True)


def hosmer_lemeshow(y, p, groups: int = 10) -> dict[str, float]:
    t = calibration_table(y, p, groups)
    exp_e = t["mean_pred"] * t["n"]
    obs_e = t["observed"] * t["n"]
    stat = float((((obs_e - exp_e) ** 2) / (exp_e * (1 - t["mean_pred"]))).sum())
    dof = len(t) - 2
    return {"statistic": stat, "dof": dof, "p_value": float(stats.chi2.sf(stat, dof))}


# ---------------------------------------------------------------------------
# Stability
# ---------------------------------------------------------------------------
def psi(expected, actual, bins: int = 10) -> tuple[float, pd.DataFrame]:
    """Population Stability Index with quantile bins of ``expected``.
    < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant shift."""
    expected, actual = np.asarray(expected, dtype=float), np.asarray(actual, dtype=float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    parts = (a - e) * np.log(a / e)
    table = pd.DataFrame({"bin": range(len(e)), "expected_pct": e, "actual_pct": a, "psi_part": parts})
    return float(parts.sum()), table


PSI_BANDS = ["stable", "moderate shift", "significant shift"]


def psi_band(v: float) -> str:
    return PSI_BANDS[0 if v < 0.1 else 1 if v < 0.25 else 2]


def feature_psi(train: pd.DataFrame, other: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for c in columns:
        v, _ = psi(train[c].dropna(), other[c].dropna())
        rows.append({"feature": c, "psi": v, "band": psi_band(v)})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def coefficient_stability(fold_coefs: pd.DataFrame, final_coefs: pd.Series) -> pd.DataFrame:
    t = fold_coefs.copy()
    t["mean"], t["std"] = fold_coefs.mean(axis=1), fold_coefs.std(axis=1)
    t["final"] = final_coefs.reindex(t.index)
    signs = np.sign(fold_coefs)
    t["sign_flips"] = (signs.nunique(axis=1) > 1) & (fold_coefs.abs().min(axis=1) > 0.05)
    return t


# ---------------------------------------------------------------------------
# Influence
# ---------------------------------------------------------------------------
def influence_summary(design: pd.DataFrame, y, top_frac: float = 0.01) -> dict:
    """Influence diagnostics on the unpenalised GLM.

    * Cook's distance and leverage counts (descriptive).
    * DFBETAS: change of each coefficient, in SE units, when ONE observation is
      deleted - the standard single-point influence measure (gate: max |DFBETAS| < 1).
    * Sensitivity: coefficient shift after dropping the top ``top_frac`` Cook's-D
      points. Informational only: removing the points that disagree most with the
      fit moves the coefficients toward them by construction.
    """
    X = sm.add_constant(design, has_constant="add")
    y = np.asarray(y, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        glm = sm.GLM(y, X, family=sm.families.Binomial()).fit()
        infl = glm.get_influence(observed=False)
        cooks = np.asarray(infl.cooks_distance[0])
        lev = np.asarray(infl.hat_matrix_diag)
        dfbetas = pd.DataFrame(np.asarray(infl.dfbetas), columns=X.columns).drop(columns="const")
        n, k = X.shape
        top = np.argsort(cooks)[-max(1, int(top_frac * n)):]
        keep = np.setdiff1d(np.arange(n), top)
        refit = sm.GLM(y[keep], X.iloc[keep], family=sm.families.Binomial()).fit()
    shift_in_se = ((refit.params - glm.params).abs() / glm.bse).drop("const")
    abs_dfb = dfbetas.abs()
    return {
        "n": int(n), "threshold_4_over_n": 4 / n, "n_above_4_over_n": int((cooks > 4 / n).sum()),
        "max_cooks": float(cooks.max()), "n_high_leverage": int((lev > 3 * k / n).sum()),
        "max_abs_dfbetas": float(abs_dfb.to_numpy().max()), "max_dfbetas_term": str(abs_dfb.max().idxmax()),
        "n_obs_dfbetas_above_2_sqrt_n": int((abs_dfb > 2 / np.sqrt(n)).any(axis=1).sum()),
        "drop_top_pct_max_coef_shift_se": float(shift_in_se.max()),
        "drop_top_pct_worst_term": str(shift_in_se.idxmax()),
        "cooks": cooks,
    }


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------
def youden_threshold(y, p) -> dict:
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    i = int(np.argmax(j))
    t = float(thr[i])
    pred = (np.asarray(p) >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"threshold": t, "tpr": float(tpr[i]), "fpr": float(fpr[i]), "tp": int(tp), "fp": int(fp),
            "fn": int(fn), "tn": int(tn), "precision": float(tp / max(tp + fp, 1)),
            "flagged_share": float(pred.mean())}


def precision_threshold(y, p, target_precision: float) -> dict:
    """Lowest threshold whose precision >= target (business: 'flag pitches likely to be whiffed')."""
    order = np.argsort(-np.asarray(p))
    ys = np.asarray(y)[order]
    ps = np.asarray(p)[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    ok = np.where(prec >= target_precision)[0]
    if not len(ok):
        return {"threshold": None, "target_precision": target_precision}
    i = ok[-1]
    t = float(ps[i])
    pred = (np.asarray(p) >= t).astype(int)
    tn, fp, fn, tp_ = confusion_matrix(y, pred).ravel()
    return {"threshold": t, "target_precision": target_precision, "precision": float(tp_ / max(tp_ + fp, 1)),
            "recall": float(tp_ / max(tp_ + fn, 1)), "flagged_share": float(pred.mean()),
            "tp": int(tp_), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


# ---------------------------------------------------------------------------
# Check bookkeeping (same convention as phase 1: severity prefix in the name)
# ---------------------------------------------------------------------------
BLOCKING, WARNING = "blocking", "warning"


@dataclass
class ValidationCheck:
    name: str
    severity: str
    passed: bool
    value: float | str | None = None
    threshold: str = ""
    detail: str = ""

    @property
    def check_name(self) -> str:
        return f"{self.severity}:{self.name}"


@dataclass
class CheckSuite:
    checks: list[ValidationCheck] = field(default_factory=list)

    def add(self, name, severity, passed, value=None, threshold="", detail=""):
        self.checks.append(ValidationCheck(name, severity, bool(passed), value, threshold, detail))

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame([{"check": c.check_name, "severity": c.severity, "passed": c.passed,
                              "value": c.value, "threshold": c.threshold, "detail": c.detail}
                             for c in self.checks])

    def blocking_failures(self) -> list[ValidationCheck]:
        return [c for c in self.checks if c.severity == BLOCKING and not c.passed]
