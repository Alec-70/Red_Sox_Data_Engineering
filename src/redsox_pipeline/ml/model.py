"""Model definitions: preprocessing, baselines, tuned L2 logistic regression,
an unpenalised statsmodels twin for inference, and a GBM benchmark."""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, PolynomialFeatures, StandardScaler

from . import features as F

COUNT_STATES = list(dict.fromkeys(F.COUNT_MERGE.get(f"{b}-{s}", f"{b}-{s}") for b in range(4) for s in range(3)))
CATEGORIES = {
    "pitch_family": F.FAMILIES,
    "count_state": COUNT_STATES,
    "same_side": ["opposite", "same"],
}
REFERENCE_LEVELS = {"pitch_family": "fastball", "count_state": "0-0", "same_side": "opposite"}


class ModelFitError(RuntimeError):
    """Raised when a fit does not converge or the design is degenerate."""


# ---------------------------------------------------------------------------
# Family-nested standardisation: one slope per (family, feature)
# ---------------------------------------------------------------------------
class FamilyNestedScaler(BaseEstimator, TransformerMixin):
    """Standardise each physics feature *within* its pitch family and nest it.

    Output column ``"{family}:{feature}"`` equals the within-family z-score for
    rows of that family and 0 elsewhere. Combined with family dummies this is a
    full family x feature interaction whose coefficients read directly as
    "effect of +1 SD of this feature, for this family", and the family dummy is
    the effect at the family's average physics.
    """

    def __init__(self, family_features: dict[str, list[str]] | None = None,
                 quadratic: dict[str, list[str]] | None = None, family_col: str = "pitch_family"):
        self.family_features = family_features
        self.quadratic = quadratic
        self.family_col = family_col

    def _spec(self) -> dict[str, list[str]]:
        return self.family_features or {
            "fastball": F.FASTBALL_PHYSICS,
            "breaking": F.SECONDARY_PHYSICS,
            "offspeed": F.SECONDARY_PHYSICS,
        }

    def _quad(self) -> dict[str, list[str]]:
        return F.QUADRATIC_PHYSICS if self.quadratic is None else self.quadratic

    def fit(self, X: pd.DataFrame, y=None):
        """Within-family mean/sd for z-scores; quadratic terms are z^2 re-standardised
        with training statistics (so the linear term reads as the slope at the family mean)."""
        self.stats_, self.quad_stats_ = {}, {}
        for fam, cols in self._spec().items():
            sub = X.loc[X[self.family_col] == fam, cols].astype(float)
            sd = sub.std(ddof=0).replace(0, 1.0)
            self.stats_[fam] = (sub.mean(), sd)
            qcols = self._quad().get(fam, [])
            if qcols:
                z2 = ((sub[qcols] - sub[qcols].mean()) / sd[qcols]) ** 2
                self.quad_stats_[fam] = (z2.mean(), z2.std(ddof=0).replace(0, 1.0))
        self.feature_names_out_ = [f"{fam}:{c}" for fam, cols in self._spec().items() for c in cols]
        self.feature_names_out_ += [f"{fam}:{c}^2" for fam in self._spec() for c in self._quad().get(fam, [])]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        out, quad = [], []
        fam_col = X[self.family_col].to_numpy()
        for fam, cols in self._spec().items():
            mean, sd = self.stats_[fam]
            z = (X[cols].astype(float) - mean) / sd
            mask = (fam_col == fam)[:, None]
            out.append(np.where(mask, z.to_numpy(), 0.0))
            qcols = self._quad().get(fam, [])
            if qcols:
                m2, s2 = self.quad_stats_[fam]
                q = (z[qcols] ** 2 - m2) / s2
                quad.append(np.where(mask, q.to_numpy(), 0.0))
        return np.hstack(out + quad)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip each column to its [lower, upper] training quantiles (tames extreme locations)."""

    def __init__(self, lower: float = 0.005, upper: float = 0.995):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(arr, self.lower, axis=0)
        self.hi_ = np.nanquantile(arr, self.upper, axis=0)
        self.n_features_in_ = arr.shape[1]
        self.feature_names_in_ = np.asarray(getattr(X, "columns", [f"x{i}" for i in range(arr.shape[1])]),
                                            dtype=object)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else self.feature_names_in_, dtype=object)


def build_location_transformer(degree: int = 3) -> Pipeline:
    """Clip -> centre -> full polynomial (incl. height x inside interactions) -> rescale.

    Chosen over B-splines: same validation log loss, best AIC, condition number
    46 vs ~400 for splines (see docs, decision 'location encoding').
    """
    return Pipeline([
        ("clip", QuantileClipper()),
        ("center", StandardScaler()),
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("scale", StandardScaler()),
    ])


def nested_input_columns() -> list[str]:
    return sorted(set(F.FASTBALL_PHYSICS) | set(F.SECONDARY_PHYSICS)) + ["pitch_family"]


def build_preprocessor(location_degree: int = 3) -> ColumnTransformer:
    cats = list(CATEGORIES)
    return ColumnTransformer(
        transformers=[
            ("phys", FamilyNestedScaler(), nested_input_columns()),
            ("loc", build_location_transformer(location_degree), F.LOCATION_FEATURES),
            ("ctl", StandardScaler(), F.NUMERIC_CONTROLS),
            ("cat", OneHotEncoder(categories=[CATEGORIES[c] for c in cats],
                                  drop=[REFERENCE_LEVELS[c] for c in cats],
                                  sparse_output=False, handle_unknown="error"), cats),
        ],
        verbose_feature_names_out=False,
    )


def build_logit_pipeline(C: float = 1.0, max_iter: int = 5000) -> Pipeline:
    return Pipeline([
        ("prep", build_preprocessor()),
        ("clf", LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=max_iter)),
    ])


def assert_converged(pipe: Pipeline) -> None:
    clf = pipe.named_steps["clf"]
    if int(np.max(clf.n_iter_)) >= clf.max_iter:
        raise ModelFitError(f"LogisticRegression did not converge in {clf.max_iter} iterations")


def fit_logit(X: pd.DataFrame, y: pd.Series, C: float) -> Pipeline:
    """Fit and *fail loudly* on non-convergence (sklearn's warning is promoted to an error)."""
    from sklearn.exceptions import ConvergenceWarning
    pipe = build_logit_pipeline(C)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            pipe.fit(X, y)
        except ConvergenceWarning as exc:
            raise ModelFitError(str(exc)) from exc
    assert_converged(pipe)
    return pipe


# ---------------------------------------------------------------------------
# Baselines and benchmark
# ---------------------------------------------------------------------------
def build_constant_baseline() -> DummyClassifier:
    return DummyClassifier(strategy="prior")


def build_pitch_type_baseline() -> Pipeline:
    return Pipeline([
        ("prep", ColumnTransformer([("pt", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                                     ["pitch_type_code"])])),
        ("clf", LogisticRegression(C=1.0, max_iter=2000)),
    ])


def build_gbm_benchmark(seed: int) -> Pipeline:
    num = sorted(set(F.FASTBALL_PHYSICS) | set(F.SECONDARY_PHYSICS)) + F.LOCATION_FEATURES + F.NUMERIC_CONTROLS
    cats = list(CATEGORIES)
    prep = ColumnTransformer([
        ("num", "passthrough", num),
        ("cat", OrdinalEncoder(categories=[CATEGORIES[c] for c in cats]), cats),
    ])
    n_num = len(num)
    gbm = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=400, max_leaf_nodes=31, min_samples_leaf=40,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
        categorical_features=list(range(n_num, n_num + len(cats))), random_state=seed)
    return Pipeline([("prep", prep), ("clf", gbm)])


# ---------------------------------------------------------------------------
# Time-based cross-validation for the regularisation strength
# ---------------------------------------------------------------------------
def monthly_expanding_folds(dates: pd.Series, first_val_month: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window folds by calendar month: train on all months before M, validate on M."""
    month = pd.to_datetime(dates).dt.month.to_numpy()
    folds = []
    for m in sorted(set(month)):
        if m < first_val_month:
            continue
        tr, va = np.where(month < m)[0], np.where(month == m)[0]
        if len(tr) and len(va):
            folds.append((tr, va))
    return folds


@dataclass
class TuningResult:
    table: pd.DataFrame            # one row per (C, fold)
    summary: pd.DataFrame          # mean / std per C
    best_C: float


def tune_C(X: pd.DataFrame, y: pd.Series, dates: pd.Series, grid: list[float]) -> TuningResult:
    rows = []
    for C in grid:
        for k, (tr, va) in enumerate(monthly_expanding_folds(dates)):
            pipe = fit_logit(X.iloc[tr], y.iloc[tr], C)
            p = pipe.predict_proba(X.iloc[va])[:, 1]
            rows.append({"C": C, "fold": k, "val_month": int(pd.to_datetime(dates.iloc[va]).dt.month.iloc[0]),
                         "n_val": len(va), "log_loss": log_loss(y.iloc[va], p),
                         "auc": roc_auc_score(y.iloc[va], p)})
    table = pd.DataFrame(rows)
    summary = table.groupby("C").agg(log_loss_mean=("log_loss", "mean"), log_loss_std=("log_loss", "std"),
                                     auc_mean=("auc", "mean"), auc_std=("auc", "std")).reset_index()
    best = float(summary.loc[summary["log_loss_mean"].idxmin(), "C"])
    return TuningResult(table, summary, best)


def fold_coefficients(X: pd.DataFrame, y: pd.Series, dates: pd.Series, C: float) -> pd.DataFrame:
    """Coefficients of the chosen model refitted on every CV fold (stability check)."""
    out = {}
    for k, (tr, _) in enumerate(monthly_expanding_folds(dates)):
        pipe = fit_logit(X.iloc[tr], y.iloc[tr], C)
        names = pipe.named_steps["prep"].get_feature_names_out()
        out[f"fold_{k}"] = pd.Series(pipe.named_steps["clf"].coef_[0], index=names)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# statsmodels twin for inference (SEs, p-values, CIs)
# ---------------------------------------------------------------------------
@dataclass
class InferenceModel:
    result: object                  # statsmodels LogitResults
    design_columns: list[str]
    condition_number: float


def fit_inference_model(prep_fitted: ColumnTransformer, X: pd.DataFrame, y: pd.Series) -> InferenceModel:
    """Unpenalised Logit on the *same* transformed design as the sklearn pipeline.

    Perfect separation and non-convergence are errors, not warnings.
    """
    from statsmodels.tools.sm_exceptions import ConvergenceWarning as SMConvergenceWarning
    from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

    names = list(prep_fitted.get_feature_names_out())
    Xt = pd.DataFrame(prep_fitted.transform(X), columns=names, index=X.index)
    design = sm.add_constant(Xt, has_constant="add")
    cond = float(np.linalg.cond(design.to_numpy()))
    with warnings.catch_warnings():
        warnings.simplefilter("error", PerfectSeparationWarning)
        warnings.simplefilter("error", SMConvergenceWarning)
        try:
            res = sm.Logit(y.astype(float), design).fit(method="newton", maxiter=100, disp=0)
        except (PerfectSeparationWarning, SMConvergenceWarning, np.linalg.LinAlgError) as exc:
            raise ModelFitError(f"statsmodels Logit failed: {exc}") from exc
    if not res.mle_retvals.get("converged", False):
        raise ModelFitError("statsmodels Logit did not converge")
    return InferenceModel(res, ["const"] + names, cond)


def transformed_design(prep_fitted: ColumnTransformer, X: pd.DataFrame) -> pd.DataFrame:
    names = list(prep_fitted.get_feature_names_out())
    return pd.DataFrame(prep_fitted.transform(X), columns=names, index=X.index)


def clone_unfitted(est):
    return clone(est)
