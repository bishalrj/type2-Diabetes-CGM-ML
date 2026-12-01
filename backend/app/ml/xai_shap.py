"""SHAP global and local explainability engine with caching and visualization."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Optional

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.pipeline import Pipeline

from app.config import get_settings
from app.ml.feature_engineering import ALL_MODEL_FEATURE_NAMES

logger = logging.getLogger(__name__)

# Process-level caches to reuse loaded pipelines, SHAP explainers, and global explanations
_PIPELINE_BUNDLE_CACHE: dict[str, dict[str, Any]] = {}
_SHAP_EXPLAINER_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_GLOBAL_SHAP_MEM_CACHE: dict[tuple[str, str, str], dict[str, Any]] = {}
_PLOT_LOCK = threading.Lock()


def load_cached_bundle(artifact_path: str | Path) -> dict[str, Any]:
    """Load and cache a serialized joblib model bundle."""
    key = str(Path(artifact_path).resolve())
    if key not in _PIPELINE_BUNDLE_CACHE:
        _PIPELINE_BUNDLE_CACHE[key] = joblib.load(key)
    return _PIPELINE_BUNDLE_CACHE[key]


def transform_for_classifier(
    pipeline: Pipeline,
    X_raw: pd.DataFrame,
    base_feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Apply preprocessing steps prior to the final classifier.
    Returns (X_imputed_unscaled, X_classifier_input, transformed_feature_names).
    """
    imputer = pipeline.named_steps.get("imputer")
    scaler = pipeline.named_steps.get("scaler")

    if imputer is not None:
        X_imp = imputer.transform(X_raw)
        if hasattr(imputer, "get_feature_names_out"):
            raw_names = list(imputer.get_feature_names_out(base_feature_names))
            feat_names = [
                n.replace("missingindicator_", "") + " (missing indicator)"
                if n.startswith("missingindicator_")
                else n
                for n in raw_names
            ]
        else:
            feat_names = list(base_feature_names)
    else:
        X_imp = X_raw.to_numpy(dtype=float)
        feat_names = list(base_feature_names)

    X_clf = scaler.transform(X_imp) if scaler is not None else X_imp
    return np.asarray(X_imp, dtype=float), np.asarray(X_clf, dtype=float), feat_names


def _extract_positive_class_shap(
    shap_values: Any,
    expected_value: Any,
    n_samples: int,
    n_features: int,
) -> tuple[np.ndarray, float]:
    """Normalize SHAP output across tree/linear explainers and SHAP versions to class-1 (n, f)."""
    if isinstance(shap_values, list):
        sv = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0], dtype=float)
    else:
        sv = np.asarray(shap_values, dtype=float)

    if sv.ndim == 3 and sv.shape[-1] == 2:
        sv = sv[:, :, 1]
    elif sv.ndim == 1:
        sv = sv.reshape(1, -1)

    if sv.shape != (n_samples, n_features):
        sv = sv.reshape(n_samples, n_features)

    if isinstance(expected_value, (list, tuple, np.ndarray)):
        ev_arr = np.asarray(expected_value, dtype=float).ravel()
        base_val = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
    else:
        base_val = float(expected_value)

    return sv, base_val


class _XGBNativeTreeSHAPAdapter:
    """
    Uses XGBoost's native C++ TreeSHAP (`pred_contribs=True`) when shap.TreeExplainer
    encounters XGBoost >=3.1 base_score array-string formatting (`[5E-1]`).
    """

    def __init__(self, model: xgb.XGBClassifier) -> None:
        self._booster = model.get_booster()
        self.expected_value = 0.0

    def shap_values(self, X: np.ndarray) -> np.ndarray:
        dmat = xgb.DMatrix(np.asarray(X, dtype=float))
        contribs = self._booster.predict(dmat, pred_contribs=True)
        self.expected_value = float(contribs[0, -1]) if len(contribs) > 0 else 0.0
        return np.asarray(contribs[:, :-1], dtype=float)


def get_or_build_shap_context(
    bundle: dict[str, Any],
    background_data: dict[str, Any],
    max_background_samples: int = 100,
) -> dict[str, Any]:
    """Build or retrieve cached SHAP explainer and background matrix for a model version/key."""
    cache_key = (str(bundle["model_version"]), str(bundle["model_key"]))
    if cache_key in _SHAP_EXPLAINER_CACHE:
        return _SHAP_EXPLAINER_CACHE[cache_key]

    pipeline: Pipeline = bundle["pipeline"]
    feature_names: list[str] = bundle.get("feature_names", ALL_MODEL_FEATURE_NAMES)
    X_train_sample: pd.DataFrame = background_data["X_train_sample"][feature_names]
    bg_slice = X_train_sample.iloc[: min(len(X_train_sample), max_background_samples)]

    X_bg_imp, X_bg_clf, transformed_names = transform_for_classifier(
        pipeline, bg_slice, feature_names
    )
    clf = pipeline.named_steps["clf"]
    algorithm = str(bundle.get("algorithm", ""))

    if "Logistic" in algorithm or hasattr(clf, "coef_"):
        explainer = shap.LinearExplainer(clf, X_bg_clf)
        explainer_type = "LinearExplainer"
    else:
        try:
            explainer = shap.TreeExplainer(clf)
            explainer_type = "TreeExplainer"
        except ValueError as exc:
            if isinstance(clf, xgb.XGBClassifier) and "could not convert string to float" in str(exc):
                explainer = _XGBNativeTreeSHAPAdapter(clf)
                explainer_type = "XGBoostNativeTreeSHAP"
            else:
                raise

    ctx = {
        "explainer": explainer,
        "explainer_type": explainer_type,
        "transformed_feature_names": transformed_names,
        "base_feature_names": feature_names,
        "X_bg_imp": X_bg_imp,
        "X_bg_clf": X_bg_clf,
    }
    _SHAP_EXPLAINER_CACHE[cache_key] = ctx
    return ctx


def _compute_shap_matrix(
    ctx: dict[str, Any],
    X_clf: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Evaluate SHAP values and scalar expected base value for transformed inputs."""
    explainer = ctx["explainer"]
    raw_sv = explainer.shap_values(X_clf)
    return _extract_positive_class_shap(
        shap_values=raw_sv,
        expected_value=explainer.expected_value,
        n_samples=X_clf.shape[0],
        n_features=X_clf.shape[1],
    )


def compute_global_shap(
    bundle: dict[str, Any],
    background_data: dict[str, Any],
    output_dir: Path,
    force_recompute: bool = False,
) -> dict[str, Any]:
    """
    Compute (or load cached) global SHAP feature importance, summary bar plot,
    beeswarm plot, and signed contribution analysis.
    """
    settings = get_settings()
    model_version = str(bundle["model_version"])
    model_key = str(bundle["model_key"])
    cache_key = (model_version, model_key, str(output_dir.resolve()))

    output_dir.mkdir(parents=True, exist_ok=True)
    cache_json_path = output_dir / "global_shap_cache.json"

    if not force_recompute:
        if cache_key in _GLOBAL_SHAP_MEM_CACHE:
            return _GLOBAL_SHAP_MEM_CACHE[cache_key]
        if cache_json_path.exists():
            cached = json.loads(cache_json_path.read_text(encoding="utf-8"))
            _GLOBAL_SHAP_MEM_CACHE[cache_key] = cached
            return cached

    ctx = get_or_build_shap_context(
        bundle=bundle,
        background_data=background_data,
        max_background_samples=settings.xai_shap_background_samples,
    )
    pipeline: Pipeline = bundle["pipeline"]
    base_names: list[str] = ctx["base_feature_names"]
    transformed_names: list[str] = ctx["transformed_feature_names"]

    X_eval_raw: pd.DataFrame = background_data.get("X_test", background_data["X_train_sample"])[base_names]
    max_eval = min(len(X_eval_raw), settings.xai_shap_background_samples)
    X_eval_slice = X_eval_raw.iloc[:max_eval]

    X_eval_imp, X_eval_clf, _ = transform_for_classifier(pipeline, X_eval_slice, base_names)
    sv_matrix, base_value = _compute_shap_matrix(ctx, X_eval_clf)

    mean_abs = np.mean(np.abs(sv_matrix), axis=0)
    mean_signed = np.mean(sv_matrix, axis=0)
    max_abs = np.max(np.abs(sv_matrix), axis=0)
    order = np.argsort(mean_abs)[::-1]

    feature_contributions: list[dict[str, Any]] = []
    for rank, idx in enumerate(order, start=1):
        fname = transformed_names[idx]
        # Direction correlation with higher feature value (spearman-like sign via covariance)
        col_vals = X_eval_imp[:, idx]
        col_sv = sv_matrix[:, idx]
        if np.std(col_vals) > 1e-9 and np.std(col_sv) > 1e-9:
            corr = float(np.corrcoef(col_vals, col_sv)[0, 1])
            value_trend = "higher_value_increases_score" if corr > 0.05 else (
                "higher_value_decreases_score" if corr < -0.05 else "non_monotonic_or_mixed"
            )
        else:
            corr = 0.0
            value_trend = "constant_or_sparse"

        feature_contributions.append(
            {
                "rank": rank,
                "feature": fname,
                "mean_abs_shap": round(float(mean_abs[idx]), 5),
                "mean_signed_shap": round(float(mean_signed[idx]), 5),
                "max_abs_shap": round(float(max_abs[idx]), 5),
                "value_contribution_correlation": round(corr, 4),
                "learned_direction_pattern": value_trend,
            }
        )

    bar_path = output_dir / "shap_summary_bar.png"
    beeswarm_path = output_dir / "shap_beeswarm.png"

    with _PLOT_LOCK:
        # 1. SHAP Summary Bar Plot
        plt.figure(figsize=(9, 6), dpi=150)
        shap.summary_plot(
            sv_matrix,
            features=X_eval_imp,
            feature_names=transformed_names,
            plot_type="bar",
            max_display=15,
            show=False,
        )
        plt.title(f"Global SHAP Feature Importance — {bundle['model_name']} ({model_version})")
        plt.tight_layout()
        plt.savefig(bar_path, bbox_inches="tight")
        plt.close("all")

        # 2. SHAP Beeswarm Plot
        plt.figure(figsize=(9.5, 6.2), dpi=150)
        shap.summary_plot(
            sv_matrix,
            features=X_eval_imp,
            feature_names=transformed_names,
            plot_type="dot",
            max_display=15,
            show=False,
        )
        plt.title(f"Global SHAP Beeswarm Summary — {bundle['model_name']} ({model_version})")
        plt.tight_layout()
        plt.savefig(beeswarm_path, bbox_inches="tight")
        plt.close("all")

    result = {
        "model_key": model_key,
        "model_name": bundle["model_name"],
        "model_version": model_version,
        "algorithm": bundle["algorithm"],
        "explainer_type": ctx["explainer_type"],
        "samples_evaluated": int(max_eval),
        "expected_base_value": round(base_value, 5),
        "top_features": feature_contributions[:20],
        "all_features_count": len(feature_contributions),
        "plots": {
            "shap_summary_bar": str(bar_path),
            "shap_beeswarm": str(beeswarm_path),
        },
        "cache_hit": False,
    }

    cache_json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    _GLOBAL_SHAP_MEM_CACHE[cache_key] = result
    return result


def compute_local_shap(
    bundle: dict[str, Any],
    background_data: dict[str, Any],
    feature_snapshot: dict[str, Any],
    prediction_id: int,
    model_probability: float,
    output_dir: Path,
    top_n: int = 15,
) -> dict[str, Any]:
    """
    Compute local SHAP explanation for a single prediction and save waterfall, force,
    and contribution bar plots.
    """
    settings = get_settings()
    output_dir.mkdir(parents=True, exist_ok=True)
    ctx = get_or_build_shap_context(
        bundle=bundle,
        background_data=background_data,
        max_background_samples=settings.xai_shap_background_samples,
    )

    pipeline: Pipeline = bundle["pipeline"]
    base_names: list[str] = ctx["base_feature_names"]
    transformed_names: list[str] = ctx["transformed_feature_names"]

    X_row_raw = pd.DataFrame(
        [[feature_snapshot.get(col) for col in base_names]],
        columns=base_names,
        dtype=float,
    )
    X_row_imp, X_row_clf, _ = transform_for_classifier(pipeline, X_row_raw, base_names)
    sv_matrix, base_value = _compute_shap_matrix(ctx, X_row_clf)
    sv_row = sv_matrix[0]
    imp_row = X_row_imp[0]

    order = np.argsort(np.abs(sv_row))[::-1]
    all_contributions: list[dict[str, Any]] = []
    positive_contributions: list[dict[str, Any]] = []
    negative_contributions: list[dict[str, Any]] = []

    for rank, idx in enumerate(order, start=1):
        fname = transformed_names[idx]
        shap_val = float(sv_row[idx])
        base_col = fname.replace(" (missing indicator)", "")
        orig_raw = feature_snapshot.get(base_col)
        item = {
            "rank": rank,
            "feature": fname,
            "base_feature": base_col,
            "raw_value": orig_raw,
            "imputed_value": round(float(imp_row[idx]), 4),
            "was_missing": orig_raw is None,
            "shap_value": round(shap_val, 5),
            "abs_shap_value": round(abs(shap_val), 5),
            "direction": "increases_risk_score" if shap_val > 0 else (
                "decreases_risk_score" if shap_val < 0 else "neutral"
            ),
        }
        all_contributions.append(item)
        if shap_val > 0:
            positive_contributions.append(item)
        elif shap_val < 0:
            negative_contributions.append(item)

    # 1. Waterfall Plot
    explanation_obj = shap.Explanation(
        values=sv_row,
        base_values=base_value,
        data=np.round(imp_row, 3),
        feature_names=transformed_names,
    )
    waterfall_path = output_dir / f"shap_waterfall_{prediction_id}.png"
    contrib_bar_path = output_dir / f"shap_contributions_{prediction_id}.png"
    force_html_path = output_dir / f"shap_force_{prediction_id}.html"
    force_png_path = output_dir / f"shap_force_{prediction_id}.png"
    plots_dict: dict[str, str] = {
        "shap_waterfall": str(waterfall_path),
        "shap_contributions_bar": str(contrib_bar_path),
    }

    with _PLOT_LOCK:
        plt.figure(figsize=(9.5, 6.0), dpi=150)
        shap.plots.waterfall(
            explanation_obj, max_display=min(top_n, len(transformed_names)), show=False
        )
        plt.title(f"SHAP Waterfall — Prediction #{prediction_id} (p={model_probability:.3f})")
        plt.tight_layout()
        plt.savefig(waterfall_path, bbox_inches="tight")
        plt.close("all")

        # 2. Contribution Bar Chart
        top_slice = all_contributions[:top_n]
        plot_items = list(reversed(top_slice))
        labels = [i["feature"] for i in plot_items]
        vals = [i["shap_value"] for i in plot_items]
        bar_colors = ["#DC2626" if v > 0 else "#2563EB" for v in vals]

        fig, ax = plt.subplots(figsize=(9.0, 5.8), dpi=150)
        ax.barh(labels, vals, color=bar_colors, alpha=0.9)
        ax.axvline(0.0, color="#111827", lw=1.0)
        ax.set_xlabel("SHAP Contribution (Red = Increases Score, Blue = Decreases Score)")
        ax.set_title(f"Local SHAP Feature Contributions — Prediction #{prediction_id}")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(contrib_bar_path)
        plt.close(fig)

        # 3. Force Plot (HTML + static PNG where supported)
        try:
            force_vis = shap.force_plot(
                base_value,
                sv_row,
                np.round(imp_row, 3),
                feature_names=transformed_names,
                matplotlib=False,
            )
            shap.save_html(str(force_html_path), force_vis)
            plots_dict["shap_force_html"] = str(force_html_path)
        except Exception as exc:
            logger.debug("HTML force plot skipped for prediction %s: %s", prediction_id, exc)

        try:
            shap.force_plot(
                base_value,
                sv_row,
                np.round(imp_row, 3),
                feature_names=transformed_names,
                matplotlib=True,
                show=False,
            )
            plt.savefig(force_png_path, bbox_inches="tight", dpi=150)
            plt.close("all")
            plots_dict["shap_force_png"] = str(force_png_path)
        except Exception as exc:
            plt.close("all")
            logger.debug("Matplotlib force plot skipped for prediction %s: %s", prediction_id, exc)

    return {
        "method": "SHAP",
        "explainer_type": ctx["explainer_type"],
        "base_value": round(base_value, 5),
        "shap_output_sum": round(base_value + float(np.sum(sv_row)), 5),
        "model_probability": round(model_probability, 4),
        "positive_contributions": positive_contributions[:top_n],
        "negative_contributions": negative_contributions[:top_n],
        "all_feature_contributions": all_contributions,
        "plots": plots_dict,
    }
