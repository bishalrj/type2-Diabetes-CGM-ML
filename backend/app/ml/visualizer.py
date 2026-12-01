"""Visualization generator for model evaluation curves, confusion matrices, and feature importances."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.pipeline import Pipeline

from app.ml.evaluator import ModelEvaluationResult


def _extract_feature_importances(
    pipeline: Pipeline,
    base_feature_names: list[str],
) -> tuple[list[str], np.ndarray]:
    """Extract aligned feature names (including imputer missing indicators) and importance scores."""
    imputer = pipeline.named_steps.get("imputer")
    if imputer is not None and hasattr(imputer, "get_feature_names_out"):
        raw_out_names = list(imputer.get_feature_names_out(base_feature_names))
        resolved_names = [
            name.replace("missingindicator_", "") + " (missing indicator)"
            if name.startswith("missingindicator_")
            else name
            for name in raw_out_names
        ]
    else:
        resolved_names = list(base_feature_names)

    clf = pipeline.named_steps.get("clf")
    if clf is None:
        return resolved_names, np.zeros(len(resolved_names))

    if hasattr(clf, "feature_importances_"):
        importances = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        importances = np.abs(np.asarray(clf.coef_, dtype=float)).ravel()
    else:
        importances = np.zeros(len(resolved_names))

    if len(importances) != len(resolved_names):
        resolved_names = [f"feature_{i}" for i in range(len(importances))]

    return resolved_names, importances


def generate_evaluation_plots(
    results: list[ModelEvaluationResult],
    pipelines: dict[str, Pipeline],
    feature_names: list[str],
    positive_prevalence: float,
    output_dir: Path,
) -> dict[str, str]:
    """Generate and save ROC curves, PR curves, confusion matrices, feature importances, and model comparison charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: dict[str, str] = {}

    colors = ["#2563EB", "#059669", "#D97706", "#7C3AED"]

    # 1. ROC Curves
    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=150)
    for idx, res in enumerate(results):
        ax.plot(
            res.fpr,
            res.tpr,
            lw=2.2,
            color=colors[idx % len(colors)],
            label=f"{res.model_display_name} (AUC = {res.roc_auc:.3f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#6B7280", lw=1.2, label="Chance (AUC = 0.500)")
    ax.set_title("ROC Curves — Held-Out Patient-Wise Test Set")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.25)
    roc_path = output_dir / "roc_curves.png"
    fig.tight_layout()
    fig.savefig(roc_path)
    plt.close(fig)
    saved_paths["roc_curves"] = str(roc_path)

    # 2. Precision-Recall Curves
    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=150)
    for idx, res in enumerate(results):
        ax.plot(
            res.pr_recall,
            res.pr_precision,
            lw=2.2,
            color=colors[idx % len(colors)],
            label=f"{res.model_display_name} (PR-AUC = {res.pr_auc:.3f})",
        )
    ax.axhline(
        positive_prevalence,
        linestyle="--",
        color="#6B7280",
        lw=1.2,
        label=f"Baseline Prevalence ({positive_prevalence:.2f})",
    )
    ax.set_title("Precision-Recall Curves — Held-Out Patient-Wise Test Set")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision (Positive Predictive Value)")
    ax.legend(loc="lower left", frameon=True)
    ax.grid(alpha=0.25)
    pr_path = output_dir / "pr_curves.png"
    fig.tight_layout()
    fig.savefig(pr_path)
    plt.close(fig)
    saved_paths["pr_curves"] = str(pr_path)

    # 3. Confusion Matrices
    n_models = len(results)
    fig, axes = plt.subplots(1, n_models, figsize=(4.8 * n_models, 4.4), dpi=150)
    if n_models == 1:
        axes = [axes]
    for ax, res in zip(axes, results):
        cm = np.asarray(res.confusion_matrix, dtype=int)
        ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{res.model_display_name}\n(F1={res.f1_score:.3f}, Sens={res.recall:.3f})")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Neg (0)", "Pos (1)"])
        ax.set_yticklabels(["Neg (0)", "Pos (1)"])
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        max_val = max(int(cm.max()), 1)
        for i in range(2):
            for j in range(2):
                val = int(cm[i, j])
                text_color = "white" if val > max_val * 0.55 else "#111827"
                ax.text(j, i, str(val), ha="center", va="center", color=text_color, fontsize=13, fontweight="bold")
    cm_path = output_dir / "confusion_matrices.png"
    fig.tight_layout()
    fig.savefig(cm_path)
    plt.close(fig)
    saved_paths["confusion_matrices"] = str(cm_path)

    # 4. Feature Importance Plots (one per model)
    for res in results:
        pipeline = pipelines.get(res.model_key)
        if pipeline is None:
            continue
        names, scores = _extract_feature_importances(pipeline, feature_names)
        if len(scores) == 0:
            continue
        top_k = min(15, len(scores))
        top_idx = np.argsort(scores)[-top_k:]
        top_names = [names[i] for i in top_idx]
        top_scores = scores[top_idx]

        fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=150)
        ax.barh(top_names, top_scores, color="#2563EB", alpha=0.88)
        ax.set_title(f"Top {top_k} Feature Importances — {res.model_display_name}")
        ax.set_xlabel("Importance / Absolute Coefficient Magnitude")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fi_path = output_dir / f"feature_importance_{res.model_key}.png"
        fig.savefig(fi_path)
        plt.close(fig)
        saved_paths[f"feature_importance_{res.model_key}"] = str(fi_path)

    # 5. Model Comparison Chart
    metric_keys = ["roc_auc", "pr_auc", "recall", "specificity", "f1_score", "accuracy"]
    metric_labels = ["ROC-AUC", "PR-AUC", "Sensitivity", "Specificity", "F1-Score", "Accuracy"]
    x = np.arange(len(metric_keys))
    width = 0.24

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    for idx, res in enumerate(results):
        m_dict = res.to_metrics_dict()
        vals = [m_dict[k] for k in metric_keys]
        offset = (idx - (len(results) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width, label=res.model_display_name, color=colors[idx % len(colors)], alpha=0.9)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.015,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_ylim(0, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison Across Clinical & Discrimination Metrics")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", alpha=0.25)
    comp_path = output_dir / "model_comparison.png"
    fig.tight_layout()
    fig.savefig(comp_path)
    plt.close(fig)
    saved_paths["model_comparison"] = str(comp_path)

    return saved_paths


def extract_top_feature_drivers(
    pipeline: Pipeline,
    base_feature_names: list[str],
    sample_features: dict[str, Any],
    top_n: int = 8,
) -> list[dict[str, Any]]:
    """Return top model-level feature drivers paired with the current patient's observed values."""
    names, scores = _extract_feature_importances(pipeline, base_feature_names)
    if len(scores) == 0:
        return []
    total = float(np.sum(scores)) or 1.0
    ranked_idx = np.argsort(scores)[::-1][:top_n]
    drivers: list[dict[str, Any]] = []
    for idx in ranked_idx:
        fname = names[idx]
        base_key = fname.replace(" (missing indicator)", "")
        observed = sample_features.get(base_key)
        drivers.append(
            {
                "feature": fname,
                "relative_importance": round(float(scores[idx] / total), 4),
                "observed_value": observed,
            }
        )
    return drivers
