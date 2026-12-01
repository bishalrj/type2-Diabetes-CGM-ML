"""SHAP vs LIME comparative consistency and discrepancy analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import spearmanr


METHODOLOGICAL_DIFFERENCES = [
    (
        "Theoretical Formulation: SHAP computes Shapley values grounded in cooperative game theory "
        "using exact tree paths or linear background expectations, whereas LIME fits a sparse local "
        "linear ridge model over randomly perturbed synthetic samples near the target instance."
    ),
    (
        "Reference Distribution vs. Local Perturbation: SHAP measures marginal feature contributions "
        "relative to the training background dataset expectation, while LIME discretizes continuous "
        "CGM features into quartile/decile bins and weights perturbations by an exponential kernel."
    ),
    (
        "Correlated CGM Features: Glycemic metrics such as mean_glucose, gmi_percent, and "
        "tight_tir_70_140_pct are strongly correlated; TreeSHAP/LinearSHAP distribute credit across "
        "correlated features differently than LIME's L1/K-Lasso feature selection."
    ),
    (
        "Output Space: TreeSHAP on XGBoost often attributes in log-odds space whereas LIME "
        "regresses directly on predicted class probabilities, which can alter relative magnitudes."
    ),
]


def compare_shap_and_lime(
    shap_result: dict[str, Any],
    lime_result: dict[str, Any],
    top_k: int = 10,
) -> dict[str, Any]:
    """Compare SHAP and LIME rankings, top features, and contribution directions for one prediction."""
    shap_all = shap_result.get("all_feature_contributions", [])
    lime_all = lime_result.get("most_influential_features", [])

    shap_top = shap_all[:top_k]
    lime_top = lime_all[:top_k]

    shap_top_names = [item["feature"] for item in shap_top]
    lime_top_names = [item["feature"] for item in lime_top]

    shap_set = set(shap_top_names)
    lime_set = set(lime_top_names)
    shared = sorted(shap_set & lime_set)
    union = sorted(shap_set | lime_set)

    jaccard = float(len(shared) / len(union)) if union else 0.0

    shap_lookup = {item["feature"]: item for item in shap_all}
    lime_lookup = {item["feature"]: item for item in lime_all}

    rows: list[dict[str, Any]] = []
    agree_count = 0
    both_present_count = 0
    shap_ranks_for_corr: list[int] = []
    lime_ranks_for_corr: list[int] = []

    for feat in union:
        s_item = shap_lookup.get(feat)
        l_item = lime_lookup.get(feat)
        s_dir = s_item["direction"] if s_item else None
        l_dir = l_item["direction"] if l_item else None

        direction_agrees: bool | None = None
        if s_item is not None and l_item is not None:
            both_present_count += 1
            direction_agrees = s_dir == l_dir
            if direction_agrees:
                agree_count += 1
            shap_ranks_for_corr.append(int(s_item["rank"]))
            lime_ranks_for_corr.append(int(l_item["rank"]))

        rows.append(
            {
                "feature": feat,
                "in_shap_top_k": feat in shap_set,
                "in_lime_top_k": feat in lime_set,
                "shap_rank": s_item["rank"] if s_item else None,
                "shap_value": s_item["shap_value"] if s_item else None,
                "shap_direction": s_dir,
                "lime_rank": l_item["rank"] if l_item else None,
                "lime_weight": l_item["weight"] if l_item else None,
                "lime_rule": l_item["rule"] if l_item else None,
                "lime_direction": l_dir,
                "direction_agrees": direction_agrees,
            }
        )

    direction_agreement_rate = (
        round(float(agree_count / both_present_count), 4) if both_present_count > 0 else 0.0
    )

    if len(shap_ranks_for_corr) >= 3:
        corr_res = spearmanr(shap_ranks_for_corr, lime_ranks_for_corr)
        spearman_val = (
            round(float(corr_res.statistic), 4)
            if np.isfinite(corr_res.statistic)
            else None
        )
    else:
        spearman_val = None

    if jaccard >= 0.45 and direction_agreement_rate >= 0.75:
        consistency_level = "high"
    elif jaccard >= 0.25 and direction_agreement_rate >= 0.50:
        consistency_level = "moderate"
    else:
        consistency_level = "low"

    return {
        "top_k": top_k,
        "shap_top_features": shap_top_names,
        "lime_top_features": lime_top_names,
        "shared_top_features": shared,
        "overlap_count": len(shared),
        "jaccard_similarity": round(jaccard, 4),
        "direction_agreement_rate": direction_agreement_rate,
        "spearman_rank_correlation": spearman_val,
        "consistency_level": consistency_level,
        "feature_comparison": rows,
        "why_shap_and_lime_differ": METHODOLOGICAL_DIFFERENCES,
    }
