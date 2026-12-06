"""Publication-grade evaluation, statistical testing, calibration, and plotting suite.

Uses scikit-learn, SciPy, NumPy, Pandas, and Matplotlib only (no seaborn).
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
import torch
import torch.nn as nn


def _to_1d_int(arr: Any) -> np.ndarray:
    return np.asarray(arr, dtype=np.int64).ravel()


def _to_probs_2d(probs: Any) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack([1.0 - arr, arr])
    return arr


def compute_ece(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    n_bins: int = 15,
) -> Tuple[float, float, Dict[str, np.ndarray]]:
    """Compute Expected Calibration Error (ECE) and Maximum Calibration Error (MCE).

    Uses top-1 predicted class confidence vs correctness across `n_bins` uniform bins.
    """
    yt = _to_1d_int(y_true)
    yp = _to_probs_2d(y_probs)
    preds = np.argmax(yp, axis=1)
    confs = np.max(yp, axis=1)
    accs = (preds == yt).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_accs = np.zeros(n_bins, dtype=np.float64)
    bin_confs = np.zeros(n_bins, dtype=np.float64)
    bin_counts = np.zeros(n_bins, dtype=np.int64)

    n = len(yt)
    ece = 0.0
    mce = 0.0

    for b_idx in range(n_bins):
        lo, hi = bin_edges[b_idx], bin_edges[b_idx + 1]
        if b_idx == 0:
            in_bin = (confs >= lo) & (confs <= hi)
        else:
            in_bin = (confs > lo) & (confs <= hi)
        cnt = int(in_bin.sum())
        bin_counts[b_idx] = cnt
        if cnt > 0:
            acc_b = float(accs[in_bin].mean())
            conf_b = float(confs[in_bin].mean())
            bin_accs[b_idx] = acc_b
            bin_confs[b_idx] = conf_b
            gap = abs(acc_b - conf_b)
            ece += (float(cnt) / max(n, 1)) * gap
            mce = max(mce, gap)
        else:
            bin_accs[b_idx] = np.nan
            bin_confs[b_idx] = 0.5 * (lo + hi)

    details = {
        "bin_edges": bin_edges,
        "bin_accs": bin_accs,
        "bin_confs": bin_confs,
        "bin_counts": bin_counts,
    }
    return float(ece), float(mce), details


def _safe_multiclass_ovr_auc(y_true: np.ndarray, y_probs: np.ndarray) -> float:
    """Compute Macro OvR ROC-AUC with graceful handling if some classes are absent."""
    yt = _to_1d_int(y_true)
    yp = np.asarray(y_probs, dtype=np.float64)
    n_classes = yp.shape[1]
    present = np.unique(yt)
    if len(present) < 2:
        return float("nan")
    if len(present) == n_classes:
        return float(roc_auc_score(yt, yp, multi_class="ovr", average="macro"))
    aucs: List[float] = []
    for cls in present:
        y_bin = (yt == cls).astype(np.int64)
        if 0 < y_bin.sum() < len(y_bin):
            aucs.append(float(roc_auc_score(y_bin, yp[:, cls])))
    return float(np.mean(aucs)) if aucs else float("nan")


def compute_classification_metrics(
    y_true_sub: Sequence[int],
    y_probs_sub: np.ndarray,
    y_true_organ: Sequence[int],
    y_probs_organ: np.ndarray,
    y_true_mal: Sequence[int],
    y_probs_mal: np.ndarray,
    n_bins: int = 15,
) -> Dict[str, Dict[str, float]]:
    """Compute comprehensive multi-head pan-cancer classification metrics.

    Returns nested dict with keys: ``subclass``, ``organ``, and ``malignancy``.
    """
    yt_sub = _to_1d_int(y_true_sub)
    yp_sub = _to_probs_2d(y_probs_sub)
    pred_sub = np.argmax(yp_sub, axis=1)

    ece_sub, mce_sub, _ = compute_ece(yt_sub, yp_sub, n_bins=n_bins)
    sub_metrics = {
        "accuracy": float(accuracy_score(yt_sub, pred_sub)),
        "balanced_accuracy": float(balanced_accuracy_score(yt_sub, pred_sub)),
        "macro_f1": float(f1_score(yt_sub, pred_sub, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(yt_sub, pred_sub, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(yt_sub, pred_sub)),
        "cohens_kappa": float(cohen_kappa_score(yt_sub, pred_sub)),
        "macro_ovr_roc_auc": float(_safe_multiclass_ovr_auc(yt_sub, yp_sub)),
        "ece": float(ece_sub),
        "mce": float(mce_sub),
    }

    yt_org = _to_1d_int(y_true_organ)
    yp_org = _to_probs_2d(y_probs_organ)
    pred_org = np.argmax(yp_org, axis=1)
    organ_metrics = {
        "accuracy": float(accuracy_score(yt_org, pred_org)),
        "macro_f1": float(f1_score(yt_org, pred_org, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(yt_org, pred_org)),
    }

    yt_mal = _to_1d_int(y_true_mal)
    yp_mal_arr = np.asarray(y_probs_mal, dtype=np.float64)
    if yp_mal_arr.ndim == 2:
        mal_pos = yp_mal_arr[:, 1] if yp_mal_arr.shape[1] >= 2 else yp_mal_arr[:, 0]
    else:
        mal_pos = yp_mal_arr.ravel()
    pred_mal = (mal_pos >= 0.5).astype(np.int64)

    tn = int(((yt_mal == 0) & (pred_mal == 0)).sum())
    fp = int(((yt_mal == 0) & (pred_mal == 1)).sum())
    fn = int(((yt_mal == 1) & (pred_mal == 0)).sum())
    tp = int(((yt_mal == 1) & (pred_mal == 1)).sum())

    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    mal_auc = (
        float(roc_auc_score(yt_mal, mal_pos))
        if len(np.unique(yt_mal)) == 2
        else float("nan")
    )

    malignancy_metrics = {
        "accuracy": float(accuracy_score(yt_mal, pred_mal)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": float(f1_score(yt_mal, pred_mal, pos_label=1, zero_division=0)),
        "roc_auc": mal_auc,
    }

    return {
        "subclass": sub_metrics,
        "organ": organ_metrics,
        "malignancy": malignancy_metrics,
    }


def _fast_acc_and_macro_f1(yt: np.ndarray, yp: np.ndarray, n_classes: int) -> Tuple[float, float]:
    """Vectorized accuracy and Macro-F1 matching sklearn zero_division=0."""
    correct = yt == yp
    acc = float(correct.mean())
    tp = np.bincount(yt[correct], minlength=n_classes).astype(np.float64)
    true_cnt = np.bincount(yt, minlength=n_classes).astype(np.float64)
    pred_cnt = np.bincount(yp, minlength=n_classes).astype(np.float64)
    denom = true_cnt + pred_cnt
    present = denom > 0
    if not np.any(present):
        return acc, 0.0
    f1_per_cls = (2.0 * tp[present]) / denom[present]
    return acc, float(f1_per_cls.mean())


def bootstrap_confidence_intervals(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute non-parametric 95% bootstrap CIs for Accuracy and Macro-F1."""
    yt_raw = _to_1d_int(y_true)
    yp_raw = _to_1d_int(y_pred)
    if len(yt_raw) != len(yp_raw) or len(yt_raw) == 0:
        raise ValueError("y_true and y_pred must have equal non-zero length.")

    # Map arbitrary integer labels to contiguous 0..K-1 for fast bincount
    uniq = np.unique(np.concatenate([yt_raw, yp_raw]))
    yt = np.searchsorted(uniq, yt_raw)
    yp = np.searchsorted(uniq, yp_raw)
    k = len(uniq)
    n = len(yt)

    point_acc, point_f1 = _fast_acc_and_macro_f1(yt, yp, k)
    rng = np.random.default_rng(seed)

    accs = np.empty(n_boot, dtype=np.float64)
    f1s = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        accs[i], f1s[i] = _fast_acc_and_macro_f1(yt[idx], yp[idx], k)

    acc_lo, acc_hi = np.percentile(accs, [2.5, 97.5])
    f1_lo, f1_hi = np.percentile(f1s, [2.5, 97.5])

    return {
        "accuracy": {
            "point": float(point_acc),
            "mean": float(accs.mean()),
            "std": float(accs.std(ddof=1)),
            "ci_low": float(acc_lo),
            "ci_high": float(acc_hi),
        },
        "macro_f1": {
            "point": float(point_f1),
            "mean": float(f1s.mean()),
            "std": float(f1s.std(ddof=1)),
            "ci_low": float(f1_lo),
            "ci_high": float(f1_hi),
        },
        "n_boot": int(n_boot),
        "confidence_level": 0.95,
    }


def mcnemar_significance_test(
    y_true: Sequence[int],
    pred_a: Sequence[int],
    pred_b: Sequence[int],
) -> Dict[str, Any]:
    """Run McNemar paired significance test comparing predictions of two models.

    Uses exact binomial test when discordant pairs (b + c) < 25, and
    Edwards continuity-corrected chi-square test when (b + c) >= 25.
    """
    yt = _to_1d_int(y_true)
    pa = _to_1d_int(pred_a)
    pb = _to_1d_int(pred_b)
    if not (len(yt) == len(pa) == len(pb)):
        raise ValueError("y_true, pred_a, and pred_b must have identical length.")

    corr_a = pa == yt
    corr_b = pb == yt

    n11 = int((corr_a & corr_b).sum())
    n10 = int((corr_a & ~corr_b).sum())  # A right, B wrong
    n01 = int((~corr_a & corr_b).sum())  # A wrong, B right
    n00 = int((~corr_a & ~corr_b).sum())
    n_disc = n10 + n01

    if n_disc == 0:
        chi2_stat = 0.0
        chi2_p = 1.0
        exact_p = 1.0
    else:
        diff = abs(n10 - n01)
        chi2_stat = float(((max(diff - 1.0, 0.0)) ** 2) / float(n_disc))
        chi2_p = float(stats.chi2.sf(chi2_stat, df=1))
        exact_p = float(stats.binomtest(min(n10, n01), n=n_disc, p=0.5).pvalue)

    use_exact = n_disc < 25
    primary_p = exact_p if use_exact else chi2_p

    return {
        "statistic": float(chi2_stat),
        "p_value": float(primary_p),
        "exact_p_value": float(exact_p),
        "chi2_p_value": float(chi2_p),
        "method": "exact_binomial" if use_exact else "chi2_continuity_corrected",
        "b_a_right_b_wrong": n10,
        "c_a_wrong_b_right": n01,
        "n_both_right": n11,
        "n_both_wrong": n00,
        "n_discordant": n_disc,
        "significant_at_0_05": bool(primary_p < 0.05),
    }


def _save_or_close(fig: plt.Figure, save_path: Optional[Union[str, Path]]) -> plt.Figure:
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    return fig


def plot_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
    title: str = "Normalized Confusion Matrix",
    save_path: Optional[Union[str, Path]] = None,
    normalize: bool = True,
    figsize: Optional[Tuple[float, float]] = None,
    cmap: str = "Blues",
    return_figure: bool = False,
) -> Optional[plt.Figure]:
    """Plot a clean 300-DPI confusion matrix supporting both 8x8 and 26x26 classes."""
    n_cls = len(class_names)
    labels = list(range(n_cls))
    cm = confusion_matrix(_to_1d_int(y_true), _to_1d_int(y_pred), labels=labels)

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True).astype(np.float64)
        cm_disp = np.divide(cm.astype(np.float64), row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums > 0)
        vmax = 1.0
    else:
        cm_disp = cm.astype(np.float64)
        vmax = float(cm_disp.max()) if cm_disp.size else 1.0

    if figsize is None:
        if n_cls <= 10:
            figsize = (8.5, 7.2)
        else:
            figsize = (15.5, 13.5)

    fig, ax = plt.subplots(figsize=figsize, dpi=300, facecolor="#FFFFFF")
    im = ax.imshow(cm_disp, interpolation="nearest", cmap=cmap, vmin=0.0, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Proportion" if normalize else "Sample Count", fontsize=10)

    tick_fs = 9.5 if n_cls <= 10 else 7.5
    cell_fs = 8.5 if n_cls <= 10 else 6.0

    ax.set_xticks(np.arange(n_cls))
    ax.set_yticks(np.arange(n_cls))
    ax.set_xticklabels(class_names, rotation=45, ha="right", rotation_mode="anchor", fontsize=tick_fs)
    ax.set_yticklabels(class_names, fontsize=tick_fs)
    ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("True Class", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)

    thresh = 0.5 * vmax
    for i in range(n_cls):
        for j in range(n_cls):
            val = cm_disp[i, j]
            if n_cls > 12 and val < 0.005:
                continue
            txt = f"{val * 100:.0f}%" if (normalize and n_cls > 12) else (f"{val:.2f}" if normalize else f"{int(val)}")
            color = "#FFFFFF" if val > thresh else "#0F172A"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=cell_fs)

    fig.tight_layout()
    _save_or_close(fig, save_path)
    if return_figure:
        return fig
    plt.close(fig)
    return None


def plot_reliability_diagram(
    y_true: Sequence[int],
    y_probs: np.ndarray,
    n_bins: int = 15,
    title: str = "Model Calibration & Reliability Diagram",
    save_path: Optional[Union[str, Path]] = None,
    return_figure: bool = False,
) -> Optional[plt.Figure]:
    """Plot 300-DPI reliability diagram with calibration gaps and ECE/MCE badge."""
    yt = _to_1d_int(y_true)
    yp = _to_probs_2d(y_probs)
    ece, mce, details = compute_ece(yt, yp, n_bins=n_bins)

    edges = details["bin_edges"]
    accs = details["bin_accs"]
    confs = details["bin_confs"]
    counts = details["bin_counts"]
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = (edges[1] - edges[0]) * 0.85

    fig, (ax_rel, ax_hist) = plt.subplots(
        2, 1, figsize=(7.5, 7.8), dpi=300, facecolor="#FFFFFF",
        gridspec_kw={"height_ratios": [3.0, 1.0], "hspace": 0.22},
    )

    valid = ~np.isnan(accs)
    ax_rel.plot([0, 1], [0, 1], linestyle="--", color="#475569", linewidth=1.4, label="Perfect Calibration")
    ax_rel.bar(
        centers[valid], accs[valid], width=width,
        color="#2563EB", alpha=0.82, edgecolor="#1E3A8A", linewidth=0.8, label="Empirical Accuracy",
    )
    # Gap overlay between confidence and accuracy
    gap_bottom = np.minimum(accs[valid], confs[valid])
    gap_height = np.abs(confs[valid] - accs[valid])
    ax_rel.bar(
        centers[valid], gap_height, bottom=gap_bottom, width=width,
        color="#EF4444", alpha=0.28, edgecolor="#DC2626", hatch="//", linewidth=0.7, label="Calibration Gap",
    )

    ax_rel.set_xlim(0.0, 1.0)
    ax_rel.set_ylim(0.0, 1.05)
    ax_rel.set_ylabel("Accuracy", fontsize=11, fontweight="bold")
    ax_rel.set_title(title, fontsize=12.5, fontweight="bold", pad=10)
    ax_rel.grid(True, linestyle="--", alpha=0.35)
    ax_rel.spines["top"].set_visible(False)
    ax_rel.spines["right"].set_visible(False)
    ax_rel.legend(loc="upper left", frameon=True, fontsize=9.5)

    ax_rel.text(
        0.96, 0.08, f"ECE = {ece * 100:.2f}%\nMCE = {mce * 100:.2f}%\nBins = {n_bins}",
        transform=ax_rel.transAxes, ha="right", va="bottom", fontsize=10, fontweight="bold",
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F1F5F9", edgecolor="#64748B", lw=1.0),
    )

    # Confidence distribution histogram
    pct_counts = 100.0 * counts / max(int(counts.sum()), 1)
    ax_hist.bar(centers, pct_counts, width=width, color="#0D9488", alpha=0.80, edgecolor="#115E59", linewidth=0.7)
    ax_hist.set_xlim(0.0, 1.0)
    ax_hist.set_xlabel("Top-1 Predicted Confidence", fontsize=11, fontweight="bold")
    ax_hist.set_ylabel("% Samples", fontsize=10, fontweight="bold")
    ax_hist.grid(True, linestyle="--", alpha=0.35)
    ax_hist.spines["top"].set_visible(False)
    ax_hist.spines["right"].set_visible(False)

    _save_or_close(fig, save_path)
    if return_figure:
        return fig
    plt.close(fig)
    return None


def plot_training_curves(
    history: Union[Dict[str, Sequence[float]], pd.DataFrame],
    title: str = "Training & Validation Learning Curves",
    save_path: Optional[Union[str, Path]] = None,
    return_figure: bool = False,
) -> Optional[plt.Figure]:
    """Plot 300-DPI training/validation loss and metric curves from a dict or DataFrame."""
    df = pd.DataFrame(history)
    if "epoch" in df.columns:
        epochs = df["epoch"].to_numpy()
    else:
        epochs = np.arange(1, len(df) + 1)

    loss_cols = [c for c in df.columns if "loss" in c.lower()]
    metric_cols = [c for c in df.columns if c != "epoch" and c not in loss_cols and "lr" not in c.lower()]

    n_panels = int(bool(loss_cols)) + int(bool(metric_cols))
    if n_panels == 0:
        raise ValueError("history must contain at least one loss or metric column.")

    fig, axes = plt.subplots(1, n_panels, figsize=(6.8 * n_panels, 5.2), dpi=300, facecolor="#FFFFFF")
    if n_panels == 1:
        axes = [axes]

    palette = ["#2563EB", "#DC2626", "#0D9488", "#D97706", "#7C3AED", "#059669"]
    panel_idx = 0

    if loss_cols:
        ax = axes[panel_idx]
        for idx, col in enumerate(loss_cols):
            ax.plot(epochs, df[col], marker="o", markersize=3.5, linewidth=2.0,
                    color=palette[idx % len(palette)], label=col)
        if "val_loss" in df.columns:
            best_i = int(np.argmin(df["val_loss"].to_numpy()))
            ax.axvline(epochs[best_i], linestyle="--", color="#475569", alpha=0.75,
                       label=f"Best val_loss (ep {epochs[best_i]})")
        ax.set_xlabel("Epoch", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Loss", fontsize=10.5, fontweight="bold")
        ax.set_title("Loss Trajectory", fontsize=11.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=9, frameon=True)
        panel_idx += 1

    if metric_cols:
        ax = axes[panel_idx]
        for idx, col in enumerate(metric_cols):
            ax.plot(epochs, df[col], marker="s", markersize=3.5, linewidth=2.0,
                    color=palette[idx % len(palette)], label=col)
        val_metric_candidates = [c for c in metric_cols if "val" in c.lower()]
        if val_metric_candidates:
            ref_col = val_metric_candidates[0]
            best_i = int(np.argmax(df[ref_col].to_numpy()))
            ax.axvline(epochs[best_i], linestyle="--", color="#475569", alpha=0.75,
                       label=f"Best {ref_col} (ep {epochs[best_i]})")
        ax.set_xlabel("Epoch", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Score", fontsize=10.5, fontweight="bold")
        ax.set_title("Validation & Classification Metrics", fontsize=11.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=9, frameon=True)

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_or_close(fig, save_path)
    if return_figure:
        return fig
    plt.close(fig)
    return None


def plot_model_comparison_bar(
    results_dict: Union[Dict[str, Dict[str, Any]], pd.DataFrame],
    metrics: Optional[Sequence[str]] = None,
    title: str = "Model Performance Comparison",
    save_path: Optional[Union[str, Path]] = None,
    return_figure: bool = False,
) -> Optional[plt.Figure]:
    """Plot 300-DPI grouped bar chart comparing multiple models across metrics.

    Supports scalar metric values or CI dicts ``{"point": v, "ci_low": l, "ci_high": h}``.
    """
    if isinstance(results_dict, pd.DataFrame):
        model_names = list(results_dict.index.astype(str))
        metric_names = list(metrics) if metrics is not None else list(results_dict.columns)
        data = results_dict.to_dict(orient="index")
    else:
        model_names = list(results_dict.keys())
        first = results_dict[model_names[0]]
        metric_names = list(metrics) if metrics is not None else list(first.keys())
        data = results_dict

    n_models = len(model_names)
    n_metrics = len(metric_names)
    x = np.arange(n_metrics)
    total_width = 0.78
    bar_w = total_width / max(n_models, 1)

    palette = ["#1D4ED8", "#0D9488", "#D97706", "#DC2626", "#7C3AED", "#334155"]
    fig, ax = plt.subplots(figsize=(max(10.5, 2.7 * n_metrics), 6.2), dpi=300, facecolor="#FFFFFF")

    max_val = 0.0
    min_val = float("inf")
    for m_idx, m_name in enumerate(model_names):
        vals = []
        err_low = []
        err_high = []
        has_err = False
        for met in metric_names:
            raw = data[m_name][met]
            if isinstance(raw, dict):
                has_err = True
                v = float(raw.get("point", raw.get("mean", 0.0)))
                lo = max(0.0, v - float(raw.get("ci_low", v)))
                hi = max(0.0, float(raw.get("ci_high", v)) - v)
                vals.append(v)
                err_low.append(lo)
                err_high.append(hi)
                max_val = max(max_val, v + hi)
                min_val = min(min_val, v - lo)
            else:
                v = float(raw)
                vals.append(v)
                err_low.append(0.0)
                err_high.append(0.0)
                max_val = max(max_val, v)
                min_val = min(min_val, v)

        offset = (m_idx - (n_models - 1) / 2.0) * bar_w
        yerr = [err_low, err_high] if has_err else None
        bars = ax.bar(
            x + offset, vals, width=bar_w * 0.90,
            yerr=yerr, capsize=2.5 if has_err else 0,
            color=palette[m_idx % len(palette)], edgecolor="#1E293B", linewidth=0.6,
            label=m_name,
        )
        y_span = max(max_val - (max(0.0, min_val - 0.025) if min_val >= 0.85 else 0.0), 0.05)
        for bar, v, hi in zip(bars, vals, err_high):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + hi + (0.015 * y_span),
                f"{v:.4f}" if min_val >= 0.85 else f"{v:.3f}",
                ha="center", va="bottom",
                rotation=90 if n_models >= 5 else 0,
                fontsize=7.2 if n_models >= 5 else 7.8,
                fontweight="bold", color="#0F172A",
            )

    y_lo = max(0.0, round(min_val - 0.025, 2)) if min_val >= 0.85 else 0.0
    y_hi = max_val + (0.22 * max(max_val - y_lo, 0.05))
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=10.5, fontweight="bold")
    ax.set_ylim(y_lo, min(1.03, y_hi) if max_val <= 1.0 else y_hi)
    ax.set_ylabel("Score", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=48)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=True, fontsize=9.0, loc="lower center",
        bbox_to_anchor=(0.5, 1.01), ncol=min(max(n_models, 1), 3),
    )

    fig.tight_layout()
    _save_or_close(fig, save_path)
    if return_figure:
        return fig
    plt.close(fig)
    return None


def benchmark_inference_latency(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int] = (1, 3, 224, 224),
    device: str = "cuda",
    warmup: int = 20,
    runs: int = 100,
) -> Dict[str, Any]:
    """Benchmark model inference latency (ms/image and FPS) with CUDA synchronization."""
    use_cuda = (device != "cpu") and torch.cuda.is_available()
    dev = torch.device(device if use_cuda else "cpu")

    model.eval()
    model.to(dev)
    x = torch.randn(input_shape, device=dev)
    batch_size = int(input_shape[0])

    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x)
        if use_cuda:
            torch.cuda.synchronize(dev)

        timings_ms: List[float] = []
        for _ in range(runs):
            if use_cuda:
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            _ = model(x)
            if use_cuda:
                torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            timings_ms.append(((t1 - t0) * 1000.0) / float(batch_size))

    arr = np.asarray(timings_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    fps = 1000.0 / max(mean_ms, 1e-9)

    return {
        "ms_per_image": round(mean_ms, 4),
        "fps": round(fps, 2),
        "std_ms": round(float(arr.std(ddof=1)) if runs > 1 else 0.0, 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "device": str(dev),
        "batch_size": batch_size,
        "runs": int(runs),
    }
