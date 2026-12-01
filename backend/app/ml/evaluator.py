"""Model evaluation metrics and clinically oriented model selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass
class ModelEvaluationResult:
    """Complete binary classification evaluation metrics and curve coordinates."""

    model_key: str
    model_display_name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    pr_auc: float
    specificity: float
    brier_score: float
    confusion_matrix: list[list[int]]
    clinical_composite_score: float
    fpr: list[float]
    tpr: list[float]
    pr_precision: list[float]
    pr_recall: list[float]

    def to_metrics_dict(self) -> dict[str, Any]:
        """Return JSON-serializable metrics summary."""
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "sensitivity": self.recall,
            "f1_score": self.f1_score,
            "roc_auc": self.roc_auc,
            "pr_auc": self.pr_auc,
            "specificity": self.specificity,
            "brier_score": self.brier_score,
            "confusion_matrix": self.confusion_matrix,
            "clinical_composite_score": self.clinical_composite_score,
        }


def compute_clinical_composite_score(
    roc_auc: float,
    pr_auc: float,
    recall: float,
    f1: float,
    brier_score: float,
) -> float:
    """
    Compute a clinically weighted selection score that prioritizes discrimination (ROC-AUC, PR-AUC),
    sensitivity (recall) to minimize missed early T2D cases, F1 balance, and probability calibration
    (1 - Brier score) rather than raw accuracy alone.
    """
    calibration_term = max(0.0, 1.0 - brier_score)
    score = (
        0.30 * roc_auc
        + 0.25 * pr_auc
        + 0.25 * recall
        + 0.15 * f1
        + 0.05 * calibration_term
    )
    return round(float(score), 4)


def evaluate_classifier(
    model_key: str,
    model_display_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> ModelEvaluationResult:
    """Compute all required clinical classification metrics and ROC/PR curves."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    acc = float(accuracy_score(y_true_arr, y_pred))
    prec = float(precision_score(y_true_arr, y_pred, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred, zero_division=0))

    has_both_classes = len(np.unique(y_true_arr)) > 1
    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if has_both_classes else 0.5
    pr_auc = float(average_precision_score(y_true_arr, y_prob_arr)) if has_both_classes else float(np.mean(y_true_arr))
    brier = float(brier_score_loss(y_true_arr, y_prob_arr))

    if has_both_classes:
        fpr_arr, tpr_arr, _ = roc_curve(y_true_arr, y_prob_arr)
        pr_prec_arr, pr_rec_arr, _ = precision_recall_curve(y_true_arr, y_prob_arr)
    else:
        fpr_arr, tpr_arr = np.array([0.0, 1.0]), np.array([0.0, 1.0])
        pr_prec_arr, pr_rec_arr = np.array([1.0, 1.0]), np.array([0.0, 1.0])

    composite = compute_clinical_composite_score(roc_auc, pr_auc, rec, f1, brier)

    return ModelEvaluationResult(
        model_key=model_key,
        model_display_name=model_display_name,
        accuracy=round(acc, 4),
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1_score=round(f1, 4),
        roc_auc=round(roc_auc, 4),
        pr_auc=round(pr_auc, 4),
        specificity=round(specificity, 4),
        brier_score=round(brier, 4),
        confusion_matrix=[[tn, fp], [fn, tp]],
        clinical_composite_score=composite,
        fpr=[round(float(v), 4) for v in fpr_arr],
        tpr=[round(float(v), 4) for v in tpr_arr],
        pr_precision=[round(float(v), 4) for v in pr_prec_arr],
        pr_recall=[round(float(v), 4) for v in pr_rec_arr],
    )
