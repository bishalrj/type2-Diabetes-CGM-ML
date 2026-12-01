"""LIME local tabular explainability engine respecting training preprocessing."""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from sklearn.pipeline import Pipeline

from app.config import get_settings
from app.ml.feature_engineering import ALL_MODEL_FEATURE_NAMES
from app.ml.xai_shap import _PLOT_LOCK, transform_for_classifier

logger = logging.getLogger(__name__)

_LIME_EXPLAINER_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def _extract_base_feature_from_lime_rule(rule: str, feature_names: list[str]) -> str:
    """Resolve the underlying feature name from a LIME discretized rule string."""
    # Sort longest names first so prefix matches don't shadow longer feature names
    for fname in sorted(feature_names, key=len, reverse=True):
        pattern = rf"(?<![A-Za-z0-9_]){re.escape(fname)}(?![A-Za-z0-9_])"
        if re.search(pattern, rule):
            return fname
    return rule.split(" ")[0]


def get_or_build_lime_context(
    bundle: dict[str, Any],
    background_data: dict[str, Any],
) -> dict[str, Any]:
    """Initialize and cache a LimeTabularExplainer over imputed training features."""
    settings = get_settings()
    cache_key = (str(bundle["model_version"]), str(bundle["model_key"]))
    if cache_key in _LIME_EXPLAINER_CACHE:
        return _LIME_EXPLAINER_CACHE[cache_key]

    pipeline: Pipeline = bundle["pipeline"]
    base_names: list[str] = bundle.get("feature_names", ALL_MODEL_FEATURE_NAMES)
    X_train_sample: pd.DataFrame = background_data["X_train_sample"][base_names]

    X_train_imp, _, transformed_names = transform_for_classifier(
        pipeline, X_train_sample, base_names
    )

    explainer = LimeTabularExplainer(
        training_data=X_train_imp,
        feature_names=transformed_names,
        class_names=["Normoglycemic_Pattern", "Dysglycemia_Risk_Signal"],
        mode="classification",
        discretize_continuous=True,
        random_state=int(bundle.get("random_seed", settings.ml_random_seed)),
    )

    ctx = {
        "explainer": explainer,
        "transformed_feature_names": transformed_names,
        "base_feature_names": base_names,
    }
    _LIME_EXPLAINER_CACHE[cache_key] = ctx
    return ctx


def compute_local_lime(
    bundle: dict[str, Any],
    background_data: dict[str, Any],
    feature_snapshot: dict[str, Any],
    prediction_id: int,
    model_probability: float,
    output_dir: Path,
    num_features: Optional[int] = None,
    num_samples: Optional[int] = None,
) -> dict[str, Any]:
    """
    Generate local LIME explanation for a single prediction, applying the exact
    fitted preprocessing steps (scaler + classifier) to perturbed instances.
    """
    settings = get_settings()
    output_dir.mkdir(parents=True, exist_ok=True)
    n_features = num_features or settings.lime_num_features
    n_samples = num_samples or settings.lime_num_samples

    ctx = get_or_build_lime_context(bundle=bundle, background_data=background_data)
    pipeline: Pipeline = bundle["pipeline"]
    base_names: list[str] = ctx["base_feature_names"]
    transformed_names: list[str] = ctx["transformed_feature_names"]

    X_row_raw = pd.DataFrame(
        [[feature_snapshot.get(col) for col in base_names]],
        columns=base_names,
        dtype=float,
    )
    X_row_imp, _, _ = transform_for_classifier(pipeline, X_row_raw, base_names)
    instance_imp = X_row_imp[0]

    scaler = pipeline.named_steps.get("scaler")
    clf = pipeline.named_steps["clf"]

    def _predict_post_imputer(perturbed_imputed: np.ndarray) -> np.ndarray:
        arr = np.asarray(perturbed_imputed, dtype=float)
        if scaler is not None:
            arr = scaler.transform(arr)
        return clf.predict_proba(arr)

    exp = ctx["explainer"].explain_instance(
        data_row=instance_imp,
        predict_fn=_predict_post_imputer,
        labels=(1,),
        num_features=min(n_features, len(transformed_names)),
        num_samples=n_samples,
    )

    raw_list = exp.as_list(label=1)
    imp_lookup = {name: float(instance_imp[idx]) for idx, name in enumerate(transformed_names)}

    influential: list[dict[str, Any]] = []
    positive_contributions: list[dict[str, Any]] = []
    negative_contributions: list[dict[str, Any]] = []

    for rank, (rule, weight) in enumerate(raw_list, start=1):
        fname = _extract_base_feature_from_lime_rule(rule, transformed_names)
        base_col = fname.replace(" (missing indicator)", "")
        orig_raw = feature_snapshot.get(base_col)
        weight_f = float(weight)

        item = {
            "rank": rank,
            "feature": fname,
            "base_feature": base_col,
            "rule": rule,
            "raw_value": orig_raw,
            "imputed_value": round(imp_lookup.get(fname, 0.0), 4),
            "was_missing": orig_raw is None,
            "weight": round(weight_f, 5),
            "abs_weight": round(abs(weight_f), 5),
            "direction": "increases_risk_score" if weight_f > 0 else (
                "decreases_risk_score" if weight_f < 0 else "neutral"
            ),
        }
        influential.append(item)
        if weight_f > 0:
            positive_contributions.append(item)
        elif weight_f < 0:
            negative_contributions.append(item)

    local_pred = float(exp.local_pred[0]) if hasattr(exp, "local_pred") else model_probability
    intercept = float(exp.intercept[1]) if 1 in exp.intercept else 0.0
    fidelity_r2 = float(exp.score) if hasattr(exp, "score") else 0.0

    if fidelity_r2 >= 0.70:
        confidence_note = "High local linear surrogate fidelity (R^2 >= 0.70) in this neighborhood."
    elif fidelity_r2 >= 0.40:
        confidence_note = "Moderate local surrogate fidelity (0.40 <= R^2 < 0.70); interpret non-linear boundaries cautiously."
    else:
        confidence_note = "Low local surrogate fidelity (R^2 < 0.40); underlying decision boundary may be highly non-linear here."

    # Save LIME chart
    plot_items = list(reversed(influential))
    rules = [i["rule"] for i in plot_items]
    weights = [i["weight"] for i in plot_items]
    colors = ["#DC2626" if w > 0 else "#2563EB" for w in weights]

    lime_plot_path = output_dir / f"lime_explanation_{prediction_id}.png"
    with _PLOT_LOCK:
        fig, ax = plt.subplots(figsize=(9.5, 5.8), dpi=150)
        ax.barh(rules, weights, color=colors, alpha=0.9)
        ax.axvline(0.0, color="#111827", lw=1.0)
        ax.set_xlabel("LIME Local Weight (Red = Increases Score, Blue = Decreases Score)")
        ax.set_title(
            f"LIME Local Explanation — Prediction #{prediction_id} "
            f"(p={model_probability:.3f}, R^2={fidelity_r2:.3f})"
        )
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(lime_plot_path)
        plt.close(fig)

    return {
        "method": "LIME",
        "num_samples_used": int(n_samples),
        "num_features_requested": int(n_features),
        "model_probability": round(model_probability, 4),
        "local_surrogate_prediction": round(local_pred, 4),
        "intercept": round(intercept, 5),
        "local_fidelity_r2": round(fidelity_r2, 4),
        "confidence_note": confidence_note,
        "most_influential_features": influential,
        "positive_contributions": positive_contributions,
        "negative_contributions": negative_contributions,
        "plots": {
            "lime_explanation": str(lime_plot_path),
        },
    }
