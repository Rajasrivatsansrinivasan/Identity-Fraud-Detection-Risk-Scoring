"""
evaluate.py — Evaluation plots and diagnostic reports.

Generates:
  - AUC-ROC curve
  - Precision-Recall curve
  - Score distribution (fraud vs legit)
  - Feature importance (top-20)
  - Confusion matrix at chosen threshold
  - Threshold sensitivity plot
"""

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay, auc, average_precision_score,
    confusion_matrix, precision_recall_curve, roc_curve
)

from config import PLOT_DIR, TARGET_COLUMN

logger = logging.getLogger(__name__)

PLOT_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "fraud":   "#E84040",
    "legit":   "#4A90D9",
    "neutral": "#6C757D",
    "grid":    "#E9ECEF",
    "bg":      "#F8F9FA",
}


def _save(fig: plt.Figure, name: str) -> Path:
    path = PLOT_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Plot saved → %s", path)
    return path


# ── AUC-ROC ───────────────────────────────────────────────────────────────

def plot_roc(y_true, y_probs, split: str = "test") -> Path:
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 5.5), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])
    ax.plot(fpr, tpr, color=PALETTE["fraud"], lw=2.5,
            label=f"AUC-ROC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], "--", color=PALETTE["neutral"], lw=1.2, label="Random baseline")
    ax.fill_between(fpr, tpr, alpha=0.10, color=PALETTE["fraud"])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title(f"ROC Curve — {split.capitalize()} Set", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(color=PALETTE["grid"], linewidth=0.7)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    return _save(fig, f"roc_curve_{split}")


# ── Precision-Recall ──────────────────────────────────────────────────────

def plot_pr_curve(y_true, y_probs, threshold: float, split: str = "test") -> Path:
    precision, recall, thresholds = precision_recall_curve(y_true, y_probs)
    pr_auc = average_precision_score(y_true, y_probs)

    fig, ax = plt.subplots(figsize=(7, 5.5), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])
    ax.plot(recall, precision, color=PALETTE["legit"], lw=2.5,
            label=f"AUC-PR = {pr_auc:.4f}")
    ax.fill_between(recall, precision, alpha=0.10, color=PALETTE["legit"])

    # Mark chosen threshold
    idx = np.searchsorted(thresholds, threshold)
    idx = min(idx, len(precision) - 2)
    ax.scatter(recall[idx], precision[idx], zorder=5, s=100,
               color=PALETTE["fraud"], label=f"Threshold = {threshold:.3f}")

    baseline = y_true.mean()
    ax.axhline(baseline, color=PALETTE["neutral"], linestyle="--", lw=1.2,
               label=f"Baseline (fraud rate {baseline:.2%})")

    ax.set_xlabel("Recall", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_title(f"Precision-Recall Curve — {split.capitalize()} Set",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(color=PALETTE["grid"], linewidth=0.7)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    return _save(fig, f"pr_curve_{split}")


# ── Score distribution ────────────────────────────────────────────────────

def plot_score_distribution(y_true, y_probs, threshold: float) -> Path:
    fraud_scores = y_probs[y_true == 1]
    legit_scores = y_probs[y_true == 0]

    fig, ax = plt.subplots(figsize=(8, 5), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])

    bins = np.linspace(0, 1, 50)
    ax.hist(legit_scores, bins=bins, alpha=0.65, color=PALETTE["legit"],
            label=f"Legit (n={len(legit_scores):,})", density=True)
    ax.hist(fraud_scores, bins=bins, alpha=0.65, color=PALETTE["fraud"],
            label=f"Fraud (n={len(fraud_scores):,})", density=True)
    ax.axvline(threshold, color="#333", linestyle="--", lw=2,
               label=f"Decision threshold = {threshold:.3f}")

    ax.set_xlabel("Fraud Probability Score", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Fraud Score Distribution by Class", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(color=PALETTE["grid"], linewidth=0.7, axis="y")
    return _save(fig, "score_distribution")


# ── Feature importance ────────────────────────────────────────────────────

def plot_feature_importance(model, feature_cols: list[str], top_n: int = 22) -> Path:
    importances = model.feature_importances_
    fi = pd.Series(importances, index=feature_cols).nlargest(top_n)

    fig, ax = plt.subplots(figsize=(8, 0.38 * top_n + 1.5), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])

    colors = [PALETTE["fraud"] if v > fi.median() else PALETTE["legit"] for v in fi.values]
    bars = ax.barh(fi.index[::-1], fi.values[::-1], color=colors[::-1], edgecolor="white")

    ax.set_xlabel("Feature Importance (gain)", fontsize=11)
    ax.set_title(f"Top {top_n} Feature Importances", fontsize=13, fontweight="bold")
    ax.grid(color=PALETTE["grid"], linewidth=0.7, axis="x")
    ax.set_xlim(0, fi.max() * 1.15)

    for bar, val in zip(bars, fi.values[::-1]):
        ax.text(bar.get_width() + fi.max() * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=8, color="#444")

    fig.tight_layout()
    return _save(fig, "feature_importance")


# ── Confusion matrix ──────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_probs, threshold: float) -> Path:
    preds = (y_probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds)

    fig, ax = plt.subplots(figsize=(5.5, 4.5), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])
    disp = ConfusionMatrixDisplay(cm, display_labels=["Legit", "Fraud"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix (threshold={threshold:.3f})",
                 fontsize=12, fontweight="bold")
    return _save(fig, "confusion_matrix")


# ── Threshold sensitivity ─────────────────────────────────────────────────

def plot_threshold_sensitivity(y_true, y_probs) -> Path:
    precision, recall, thresholds = precision_recall_curve(y_true, y_probs)
    f1_scores = np.where(
        (precision[:-1] + recall[:-1]) > 0,
        2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1]),
        0,
    )

    fig, ax = plt.subplots(figsize=(8, 5), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])
    ax.plot(thresholds, precision[:-1], color=PALETTE["legit"],  lw=2, label="Precision")
    ax.plot(thresholds, recall[:-1],    color=PALETTE["fraud"],   lw=2, label="Recall")
    ax.plot(thresholds, f1_scores,      color="#9B59B6",           lw=2.5,
            linestyle="--", label="F1 (fraud class)")

    best_idx = np.argmax(f1_scores)
    ax.axvline(thresholds[best_idx], color="#333", linestyle=":", lw=1.5,
               label=f"Best F1 @ {thresholds[best_idx]:.3f}")

    ax.set_xlabel("Decision Threshold", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Threshold Sensitivity: Precision / Recall / F1", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(color=PALETTE["grid"], linewidth=0.7)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
    return _save(fig, "threshold_sensitivity")


# ── Combined dashboard ────────────────────────────────────────────────────

def plot_dashboard(model, X_test, y_test, feature_cols, threshold) -> Path:
    """4-panel evaluation dashboard in a single figure."""
    y_probs = model.predict_proba(X_test[feature_cols])[:, 1]

    fig = plt.figure(figsize=(15, 11), facecolor=PALETTE["bg"])
    fig.suptitle("Fraud Detection Model — Evaluation Dashboard",
                 fontsize=16, fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.32)

    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(2)]
    for ax in axes:
        ax.set_facecolor(PALETTE["bg"])

    # Panel 1: ROC
    ax = axes[0]
    fpr, tpr, _ = roc_curve(y_test, y_probs)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, color=PALETTE["fraud"], lw=2.5, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0,1],[0,1], "--", color=PALETTE["neutral"], lw=1)
    ax.fill_between(fpr, tpr, alpha=0.10, color=PALETTE["fraud"])
    ax.set_title("ROC Curve", fontweight="bold"); ax.legend(fontsize=9)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.grid(color=PALETTE["grid"], lw=0.7)

    # Panel 2: PR Curve
    ax = axes[1]
    precision, recall, ths = precision_recall_curve(y_test, y_probs)
    pr_auc = average_precision_score(y_test, y_probs)
    ax.plot(recall, precision, color=PALETTE["legit"], lw=2.5, label=f"AUC-PR = {pr_auc:.4f}")
    ax.fill_between(recall, precision, alpha=0.10, color=PALETTE["legit"])
    ax.axhline(y_test.mean(), color=PALETTE["neutral"], linestyle="--", lw=1, label="Baseline")
    ax.set_title("Precision-Recall Curve", fontweight="bold"); ax.legend(fontsize=9)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.grid(color=PALETTE["grid"], lw=0.7)

    # Panel 3: Score distribution
    ax = axes[2]
    bins = np.linspace(0, 1, 45)
    ax.hist(y_probs[y_test == 0], bins=bins, alpha=0.65,
            color=PALETTE["legit"], label="Legit", density=True)
    ax.hist(y_probs[y_test == 1], bins=bins, alpha=0.65,
            color=PALETTE["fraud"], label="Fraud", density=True)
    ax.axvline(threshold, color="#333", linestyle="--", lw=2, label=f"Threshold={threshold:.2f}")
    ax.set_title("Score Distribution", fontweight="bold"); ax.legend(fontsize=9)
    ax.set_xlabel("Fraud Probability"); ax.set_ylabel("Density")
    ax.grid(color=PALETTE["grid"], lw=0.7, axis="y")

    # Panel 4: Feature importance (top 12)
    ax = axes[3]
    fi = pd.Series(model.feature_importances_, index=feature_cols).nlargest(12)
    colors = [PALETTE["fraud"] if v > fi.median() else PALETTE["legit"] for v in fi.values]
    ax.barh(fi.index[::-1], fi.values[::-1], color=colors[::-1], edgecolor="white")
    ax.set_title("Top 12 Feature Importances", fontweight="bold")
    ax.set_xlabel("Importance (gain)")
    ax.grid(color=PALETTE["grid"], lw=0.7, axis="x")

    path = PLOT_DIR / "evaluation_dashboard.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Dashboard saved → %s", path)
    return path


# ── Run all plots ─────────────────────────────────────────────────────────

def generate_all_plots(model, X_test, y_test, feature_cols, threshold) -> list[Path]:
    y_probs = model.predict_proba(X_test[feature_cols])[:, 1]
    paths = [
        plot_roc(y_test, y_probs),
        plot_pr_curve(y_test, y_probs, threshold),
        plot_score_distribution(y_test, y_probs, threshold),
        plot_feature_importance(model, feature_cols),
        plot_confusion_matrix(y_test, y_probs, threshold),
        plot_threshold_sensitivity(y_test, y_probs),
        plot_dashboard(model, X_test, y_test, feature_cols, threshold),
    ]
    return paths
