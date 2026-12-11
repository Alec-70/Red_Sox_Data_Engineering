"""Static matplotlib figures for the notebook / HTML report.

Palette and chrome follow the project's data-viz rules: fixed categorical order
(blue, orange, aqua, yellow), single-hue blue sequential ramp, blue<->red
diverging with a gray midpoint, solid hairline grids, one y-axis per plot,
legends for >= 2 series. Every figure is also saved to reports/figures/.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]       # slots 1-4, fixed order
FAMILY_COLORS = {"fastball": SERIES[0], "breaking": SERIES[1], "offspeed": SERIES[2]}
FAMILY_EN = {"fastball": "Fastballs", "breaking": "Breaking", "offspeed": "Offspeed"}
INK, INK_2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
NEUTRAL = "#efefef"
GOOD, CRITICAL = "#0aac23", "#dc3c3d"
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("div_blue_red", ["#1757ac", "#84b9f3", NEUTRAL, "#f3a0a0", "#c43536"])
FIG_DIR: Path | None = None


def family_label(fam: str) -> str:
    return FAMILY_EN.get(fam, fam)


def apply_style(fig_dir: Path | None = None) -> None:
    global FIG_DIR
    FIG_DIR = fig_dir
    if fig_dir:
        fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "axes.unicode_minus": False,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10,
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.grid": True, "grid.color": GRID, "grid.linestyle": "-", "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2.0,
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    })


def _finish(fig, name: str, title: str | None = None):
    if title:
        # reserve ~0.5 in at the top so the suptitle never collides with subplot titles
        top = 1 - 0.5 / fig.get_size_inches()[1]
        fig.tight_layout(rect=(0, 0, 1, top))
        fig.suptitle(title, x=0.01, y=0.995, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    source = "Source: Baseball Savant Statcast / MLB Stats API, 2025 regular-season games involving the Red Sox"
    fig.text(0.01, -0.02, source, fontsize=8, color=INK_2, ha="left", va="top")
    if FIG_DIR:
        fig.savefig(FIG_DIR / f"{name}.png")
    return fig


# ---------------------------------------------------------------------------
# Exploration
# ---------------------------------------------------------------------------
def binned_rate_by_family(df: pd.DataFrame, columns: dict[str, str], target: str = "whiff", bins: int = 10):
    """Small multiples: observed whiff rate per quantile bin of each feature, one line per family."""
    n = len(columns)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 3.4 * nrow), squeeze=False)
    for ax, (col, label) in zip(axes.flat, columns.items()):
        for fam, color in FAMILY_COLORS.items():
            sub = df[df["pitch_family"] == fam][[col, target]].dropna()
            if sub[col].nunique() < 3:
                continue
            b = pd.qcut(sub[col], bins, duplicates="drop")
            g = sub.groupby(b, observed=True).agg(x=(col, "mean"), y=(target, "mean"))
            ax.plot(g["x"], g["y"] * 100, color=color, marker="o", markersize=4, label=family_label(fam))
        ax.set_title(label, fontsize=10)
        ax.set_ylabel("Whiff rate (%)")
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, bbox_to_anchor=(1.0, 1.0))
    return _finish(fig, "01_binned_whiff_by_feature", "Observed whiff rate by feature decile, per pitch family")


def correlation_heatmap(corr: pd.DataFrame, labels: dict[str, str] | None = None):
    labels = labels or {}
    names = [labels.get(c, c) for c in corr.columns]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr.to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            v = corr.iat[i, j]
            if abs(v) >= 0.4 and i != j:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="#ffffff" if abs(v) > 0.7 else INK)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("Pearson r")
    fig.tight_layout()
    return _finish(fig, "02_correlation_heatmap", "Correlation of continuous features (|r| ≥ 0.4 annotated)")


# ---------------------------------------------------------------------------
# Model selection & performance
# ---------------------------------------------------------------------------
def cv_curve(summary: pd.DataFrame, best_C: float):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, (m, label) in zip(axes, [("log_loss", "Mean log loss (lower is better)"), ("auc", "Mean AUC (higher is better)")]):
        ax.errorbar(summary["C"], summary[f"{m}_mean"], yerr=summary[f"{m}_std"], color=SERIES[0],
                    marker="o", markersize=5, capsize=3)
        ax.axvline(best_C, color=INK_2, linewidth=1)
        ax.text(best_C, ax.get_ylim()[1], f" {'chosen'} C={best_C:g}", color=INK_2, fontsize=8, va="top")
        ax.set_xscale("log")
        ax.set_xlabel("Inverse regularisation strength C (log scale)")
        ax.set_title(label, fontsize=10)
    fig.tight_layout()
    return _finish(fig, "03_cv_regularisation", "Monthly expanding-window CV: choosing the regularisation strength")


def roc_pr_curves(curves: dict[str, tuple[np.ndarray, np.ndarray]], metrics: dict[str, dict], base_rate: float):
    """curves: name -> (y_true, p). Up to 4 models, fixed colour order."""
    from sklearn.metrics import precision_recall_curve, roc_curve
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for color, (name, (y, p)) in zip(SERIES, curves.items()):
        fpr, tpr, _ = roc_curve(y, p)
        a1.plot(fpr, tpr, color=color, label=f"{name}  AUC={metrics[name]['auc']:.3f}")
        pr, rc, _ = precision_recall_curve(y, p)
        a2.plot(rc, pr, color=color, label=f"{name}  PR-AUC={metrics[name]['pr_auc']:.3f}")
    a1.plot([0, 1], [0, 1], color=AXIS, linewidth=1)
    a1.set_xlabel("False positive rate")
    a1.set_ylabel("True positive rate")
    a1.set_title("ROC curve", fontsize=10)
    a2.axhline(base_rate, color=AXIS, linewidth=1)
    a2.text(0.02, base_rate, f"{'Base rate'} {base_rate:.1%}", ha="left", va="bottom", fontsize=8, color=INK_2)
    a2.set_xlabel("Recall")
    a2.set_ylabel("Precision")
    a2.set_title("Precision-recall curve", fontsize=10)
    for a in (a1, a2):
        a.legend(loc="lower right" if a is a1 else "upper right")
    fig.tight_layout()
    return _finish(fig, "04_roc_pr_test", "Test set (September 2025) discrimination: main model vs baselines")


def calibration_plot(tables: dict[str, pd.DataFrame], extra: dict[str, dict]):
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    lim = max(t[["mean_pred", "observed"]].max().max() for t in tables.values()) * 1.08
    ax.plot([0, lim], [0, lim], color=AXIS, linewidth=1)
    ax.text(lim * 0.97, lim * 0.97, "perfect calibration", rotation=45, ha="right", va="bottom", fontsize=8, color=INK_2)
    for color, (name, t) in zip(SERIES, tables.items()):
        e = extra[name]
        ax.errorbar(t["mean_pred"], t["observed"], yerr=1.96 * t["se"], color=color, marker="o", markersize=5,
                    capsize=2, label=f"{name}  {'slope'}={e['slope']:.2f}  {'intercept'}={e['intercept']:+.2f}")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Predicted whiff probability (decile mean)")
    ax.set_ylabel("Observed whiff rate (±95% CI)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return _finish(fig, "05_calibration", "Calibration (reliability diagram)")


# ---------------------------------------------------------------------------
# Factors
# ---------------------------------------------------------------------------
def odds_ratio_forest(coef: pd.DataFrame, title: str, name: str):
    """Per-unit odds ratios with 95% CI for physics terms, grouped by family."""
    d = coef[coef["group"] == "physics"].copy()
    d["or_lo"] = np.exp(d["ci_low"] / (d["coef"] / d["coef_per_unit"]))
    d["or_hi"] = np.exp(d["ci_high"] / (d["coef"] / d["coef_per_unit"]))
    d = d.sort_values(["family", "or_per_unit"], key=lambda s: s.map({"fastball": 0, "breaking": 1, "offspeed": 2})
                      if s.name == "family" else s)
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(d) + 1.4))
    y = np.arange(len(d))[::-1]
    for yi, (_, r) in zip(y, d.iterrows()):
        c = FAMILY_COLORS[r["family"]]
        ax.plot([r["or_lo"], r["or_hi"]], [yi, yi], color=c, linewidth=2)
        ax.plot(r["or_per_unit"], yi, "o", color=c, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.axvline(1, color=INK_2, linewidth=1)
    ax.set_xscale("log")
    lo, hi = ax.get_xlim()
    ticks = [t for t in [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0] if lo <= t <= hi]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_xlim(lo, hi)
    ax.minorticks_off()
    names = [f"{family_label(r.family)} · {r.label_en} (per {r.unit})" for r in d.itertuples()]
    ax.set_yticks(y, names)
    ax.set_xlabel("Odds ratio (per unit, log scale, 95% CI; > 1 = more whiffs)")
    handles = [plt.Line2D([], [], color=c, marker="o", linewidth=2, label=family_label(f)) for f, c in FAMILY_COLORS.items()]
    ax.legend(handles=handles, loc="upper right")
    fig.tight_layout()
    return _finish(fig, name, title)


def term_bar(coef: pd.DataFrame, group: str, title: str, name: str, labels=None):
    d = coef[coef["group"] == group].copy()
    d = d.sort_values("odds_ratio")
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(d) + 1.3))
    ys = np.arange(len(d))
    ax.hlines(ys, 1, d["odds_ratio"], color=SERIES[0], linewidth=2)
    ax.errorbar(d["odds_ratio"], ys, xerr=[d["odds_ratio"] - d["or_ci_low"], d["or_ci_high"] - d["odds_ratio"]],
                fmt="o", color=SERIES[0], markersize=6, capsize=2)
    ax.axvline(1, color=INK_2, linewidth=1)
    ax.set_yticks(ys, [labels(t) if labels else t for t in d.index])
    ax.set_xlabel("Odds ratio vs reference level (95% CI)")
    fig.tight_layout()
    return _finish(fig, name, title)


def pdp_grid(pdps: list[pd.DataFrame], titles: list[str], name: str, title: str):
    n = len(pdps)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 3.3 * nrow), squeeze=False)
    for ax, d, t in zip(axes.flat, pdps, titles):
        fam = d["family"].iloc[0]
        ax.plot(d["value"], d["pred"] * 100, color=FAMILY_COLORS.get(fam, SERIES[0]))
        ax.set_title(t, fontsize=10)
        ax.set_ylabel("Mean predicted whiff (%)")
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.tight_layout()
    return _finish(fig, name, title)


def location_heatmaps(surfaces: dict[str, pd.DataFrame], name: str = "08_location_heatmap"):
    fig, axes = plt.subplots(1, len(surfaces), figsize=(4.6 * len(surfaces) + 1.2, 5.2), squeeze=False,
                             sharey=True)
    vmin = min(s["pred"].min() for s in surfaces.values()) * 100
    vmax = max(s["pred"].max() for s in surfaces.values()) * 100
    for ax, (title, s) in zip(axes.flat, surfaces.items()):
        piv = s.pivot(index="plate_z_norm", columns="plate_x", values="pred") * 100
        im = ax.imshow(piv.to_numpy(), origin="lower", cmap=SEQ_BLUE, vmin=vmin, vmax=vmax, aspect="auto",
                       extent=[piv.columns.min(), piv.columns.max(), piv.index.min(), piv.index.max()])
        half = (17 / 2 + 1.45) / 12
        ax.add_patch(Rectangle((-half, 0), 2 * half, 1, fill=False, edgecolor=INK, linewidth=1.5))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("plate_x (ft, catcher's view)")
        ax.grid(False)
    axes.flat[0].set_ylabel("Height in zone (0 = bottom, 1 = top)")
    fig.tight_layout(rect=(0, 0, 0.93, 1 - 0.5 / 5.2))
    cax = fig.add_axes([0.945, 0.15, 0.012, 0.65])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Predicted whiff probability (%)")
    fig.suptitle("Predicted whiff probability by location (black box = strike zone)", x=0.01, y=0.995, ha="left", va="top",
                 fontsize=13, fontweight="bold", color=INK)
    return _finish(fig, name)


def expected_vs_actual(d: pd.DataFrame, x: str, y: str, size: str, title: str, name: str,
                       xlabel: str, ylabel: str, label_col: str | None = None, n_labels: int = 6):
    fig, ax = plt.subplots(figsize=(6.6, 6))
    lim = max(d[x].max(), d[y].max()) * 1.08
    ax.plot([0, lim], [0, lim], color=AXIS, linewidth=1)
    sizes = 12 + 140 * (d[size] / d[size].max())
    colors = d["pitch_family"].map(FAMILY_COLORS) if "pitch_family" in d else SERIES[0]
    ax.scatter(d[x], d[y], s=sizes, c=colors, alpha=0.75, edgecolors=SURFACE, linewidths=1.5)
    if label_col:
        resid = (d[y] - d[x]).abs().sort_values(ascending=False).index[:n_labels]
        for i in resid:
            ax.annotate(d.loc[i, label_col], (d.loc[i, x], d.loc[i, y]), fontsize=7, color=INK,
                        xytext=(4, 4), textcoords="offset points")
    if "pitch_family" in d:
        handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, label=family_label(f))
                   for f, c in FAMILY_COLORS.items()]
        ax.legend(handles=handles, loc="upper left")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    return _finish(fig, name, title)


def psi_bars(t: pd.DataFrame, title: str, name: str, labels: dict[str, str] | None = None):
    labels = labels or {}
    d = t.sort_values("psi")
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(d) + 1.4))
    ys = np.arange(len(d))
    ax.barh(ys, d["psi"], color=SERIES[0], height=0.6)
    for v, lab in [(0.1, "0.10 moderate"), (0.25, "0.25 significant")]:
        ax.axvline(v, color=INK_2, linewidth=1)
        ax.text(v, len(d) - 0.4, f" {lab}", fontsize=8, color=INK_2, va="bottom")
    ax.set_yticks(ys, [labels.get(f, f) for f in d["feature"]])
    ax.set_xlabel("PSI (fit set → test set)")
    ax.set_xlim(0, max(0.3, d["psi"].max() * 1.15))
    fig.tight_layout()
    return _finish(fig, name, title)


def coefficient_stability_plot(stab: pd.DataFrame, terms: list[str], name: str = "11_coef_stability"):
    d = stab.loc[terms]
    fold_cols = [c for c in d.columns if c.startswith("fold_")]
    fig, ax = plt.subplots(figsize=(9, 0.34 * len(d) + 1.4))
    ys = np.arange(len(d))[::-1]
    for k, c in enumerate(fold_cols):
        ax.plot(d[c], ys, "o", color=SERIES[k % len(SERIES)], markersize=6, label=f"{'fold'} {k + 1}",
                markeredgecolor=SURFACE, markeredgewidth=1)
    ax.plot(d["final"], ys, "|", color=INK, markersize=14, markeredgewidth=2, label="final model")
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_yticks(ys, d.index)
    ax.set_xlabel("Standardised coefficient (log-odds per 1 SD)")
    ax.legend(loc="lower right", ncol=2)
    fig.tight_layout()
    return _finish(fig, name, "Coefficient stability across CV folds")
