"""Explainable AI orchestration service coordinating SHAP, LIME, caching, and DB persistence."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import joblib
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from app.config import get_settings
from app.ml.xai_clinical_interpreter import (
    CLINICAL_DISCLAIMER,
    build_clinical_interpretation,
)
from app.ml.xai_comparison import compare_shap_and_lime
from app.ml.xai_lime import compute_local_lime
from app.ml.xai_shap import (
    compute_global_shap,
    compute_local_shap,
    load_cached_bundle,
)
from app.models.patient import Patient
from app.models.prediction_history import PredictionHistory
from app.schemas.xai import (
    ClinicalInterpretationSchema,
    GlobalSHAPResponse,
    LocalLIMEResponse,
    LocalSHAPResponse,
    XAIComparisonResponse,
)
from app.services.prediction_service import ModelArtifactNotFoundError, PredictionService

logger = logging.getLogger(__name__)

_BACKGROUND_DATA_CACHE: dict[str, dict[str, Any]] = {}


class PredictionNotFoundError(LookupError):
    """Raised when a requested prediction_id does not exist."""


class MissingPredictionSnapshotError(ValueError):
    """Raised when a prediction record lacks a traceable feature snapshot."""


class XAIService:
    """Service layer for global and local SHAP/LIME explainability with caching."""

    @staticmethod
    def _load_background_data(manifest: dict[str, Any]) -> dict[str, Any]:
        bg_path_str = manifest.get("background_data_path")
        if not bg_path_str:
            model_ver = manifest["model_version"]
            settings = get_settings()
            bg_path_str = str(Path(settings.model_artifacts_dir) / model_ver / "background_data.joblib")

        bg_path = Path(bg_path_str).resolve()
        if not bg_path.exists():
            raise ModelArtifactNotFoundError(
                f"Background reference dataset not found at '{bg_path}'. Re-run training (`python -m app.ml.trainer`)."
            )
        key = str(bg_path)
        if key not in _BACKGROUND_DATA_CACHE:
            _BACKGROUND_DATA_CACHE[key] = joblib.load(bg_path)
        return _BACKGROUND_DATA_CACHE[key]

    @classmethod
    def _resolve_model_for_version_and_key(
        cls,
        model_version: Optional[str] = None,
        model_key: Optional[str] = None,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        manifest = PredictionService._load_manifest(model_version=model_version)
        chosen_key = model_key or manifest["selected_model_key"]
        entry = manifest["models"].get(chosen_key)
        if not entry:
            raise ModelArtifactNotFoundError(
                f"Model key '{chosen_key}' not found in manifest version '{manifest['model_version']}'."
            )
        bundle = load_cached_bundle(entry["artifact_path"])
        bg_data = cls._load_background_data(manifest)
        return bundle, bg_data, manifest

    @staticmethod
    def _get_prediction_record(db: Session, prediction_id: int) -> tuple[PredictionHistory, str]:
        row = (
            db.query(PredictionHistory, Patient.external_patient_id)
            .join(Patient, PredictionHistory.patient_id == Patient.id)
            .filter(PredictionHistory.id == prediction_id)
            .one_or_none()
        )
        if row is None:
            raise PredictionNotFoundError(f"Prediction ID {prediction_id} was not found.")
        pred_row, ext_pid = row
        if not pred_row.feature_snapshot:
            raise MissingPredictionSnapshotError(
                f"Prediction ID {prediction_id} has no saved feature_snapshot for explanation."
            )
        return pred_row, ext_pid

    @staticmethod
    def _resolve_prediction_model_identity(pred_row: PredictionHistory) -> tuple[Optional[str], Optional[str]]:
        expl = pred_row.explanation_summary or {}
        model_version = pred_row.model.model_version if pred_row.model else expl.get("model_version")
        model_key = expl.get("model_key")
        if not model_key and pred_row.model:
            model_key = pred_row.model.model_name.replace("t2d_cgm_", "")
        return model_version, model_key

    @classmethod
    async def get_global_explanation(
        cls,
        model_version: Optional[str] = None,
        model_key: Optional[str] = None,
        force_recompute: bool = False,
    ) -> GlobalSHAPResponse:
        """Compute or return cached global SHAP summary, beeswarm, and feature ranking."""
        settings = get_settings()
        bundle, bg_data, _ = cls._resolve_model_for_version_and_key(
            model_version=model_version, model_key=model_key
        )
        out_dir = (
            Path(settings.xai_artifacts_dir)
            / str(bundle["model_version"])
            / "global"
            / str(bundle["model_key"])
        )

        # Check if cached JSON exists prior to threadpool call so cache_hit reflects accurately
        cache_file = out_dir / "global_shap_cache.json"
        was_cached = (not force_recompute) and cache_file.exists()

        result = await run_in_threadpool(
            compute_global_shap,
            bundle,
            bg_data,
            out_dir,
            force_recompute,
        )
        payload = dict(result)
        payload["cache_hit"] = was_cached or bool(result.get("cache_hit", False))
        payload["clinical_interpretation_note"] = (
            "Global SHAP values summarize statistical feature importance across the evaluation cohort. "
            + CLINICAL_DISCLAIMER
        )
        return GlobalSHAPResponse(**payload)

    @classmethod
    async def explain_shap_local(
        cls,
        db: Session,
        prediction_id: int,
        top_n: int = 15,
        force_recompute: bool = False,
    ) -> LocalSHAPResponse:
        """Compute or return cached local SHAP explanation for a persisted prediction."""
        settings = get_settings()
        pred_row, ext_pid = cls._get_prediction_record(db, prediction_id)
        model_version, model_key = cls._resolve_prediction_model_identity(pred_row)
        bundle, bg_data, _ = cls._resolve_model_for_version_and_key(
            model_version=model_version, model_key=model_key
        )

        existing_summary = dict(pred_row.explanation_summary or {})
        cached_shap = existing_summary.get("shap")

        if (
            not force_recompute
            and isinstance(cached_shap, dict)
            and all(Path(p).exists() for p in cached_shap.get("plots", {}).values())
        ):
            interp = existing_summary.get("shap_clinical_interpretation") or build_clinical_interpretation(
                positive_contributions=cached_shap["positive_contributions"],
                negative_contributions=cached_shap["negative_contributions"],
                predicted_risk_category=pred_row.risk_tier,
                model_probability=pred_row.risk_probability,
                method_name="SHAP",
            )
            return LocalSHAPResponse(
                prediction_id=pred_row.id,
                patient_id=ext_pid,
                model_key=bundle["model_key"],
                model_name=bundle["model_name"],
                model_version=bundle["model_version"],
                explainer_type=cached_shap["explainer_type"],
                base_value=cached_shap["base_value"],
                shap_output_sum=cached_shap["shap_output_sum"],
                model_probability=pred_row.risk_probability,
                predicted_risk_category=pred_row.risk_tier,
                positive_contributions=cached_shap["positive_contributions"][:top_n],
                negative_contributions=cached_shap["negative_contributions"][:top_n],
                all_feature_contributions=cached_shap["all_feature_contributions"],
                plots=cached_shap["plots"],
                clinical_interpretation=ClinicalInterpretationSchema(**interp),
                cache_hit=True,
            )

        out_dir = (
            Path(settings.xai_artifacts_dir)
            / str(bundle["model_version"])
            / "local"
            / f"prediction_{pred_row.id}"
        )
        feature_snapshot = dict(pred_row.feature_snapshot or {})
        prob = float(pred_row.risk_probability)
        risk_tier = str(pred_row.risk_tier)

        shap_res = await run_in_threadpool(
            compute_local_shap,
            bundle,
            bg_data,
            feature_snapshot,
            pred_row.id,
            prob,
            out_dir,
            top_n,
        )
        interp = build_clinical_interpretation(
            positive_contributions=shap_res["positive_contributions"],
            negative_contributions=shap_res["negative_contributions"],
            predicted_risk_category=risk_tier,
            model_probability=prob,
            method_name="SHAP",
        )

        # Persist into PredictionHistory.explanation_summary for caching & traceability
        existing_summary["shap"] = shap_res
        existing_summary["shap_clinical_interpretation"] = interp
        pred_row.explanation_summary = existing_summary
        flag_modified(pred_row, "explanation_summary")
        db.commit()

        return LocalSHAPResponse(
            prediction_id=pred_row.id,
            patient_id=ext_pid,
            model_key=bundle["model_key"],
            model_name=bundle["model_name"],
            model_version=bundle["model_version"],
            explainer_type=shap_res["explainer_type"],
            base_value=shap_res["base_value"],
            shap_output_sum=shap_res["shap_output_sum"],
            model_probability=prob,
            predicted_risk_category=risk_tier,
            positive_contributions=shap_res["positive_contributions"],
            negative_contributions=shap_res["negative_contributions"],
            all_feature_contributions=shap_res["all_feature_contributions"],
            plots=shap_res["plots"],
            clinical_interpretation=ClinicalInterpretationSchema(**interp),
            cache_hit=False,
        )

    @classmethod
    async def explain_lime_local(
        cls,
        db: Session,
        prediction_id: int,
        num_features: Optional[int] = None,
        num_samples: Optional[int] = None,
        force_recompute: bool = False,
    ) -> LocalLIMEResponse:
        """Compute or return cached local LIME explanation for a persisted prediction."""
        settings = get_settings()
        pred_row, ext_pid = cls._get_prediction_record(db, prediction_id)
        model_version, model_key = cls._resolve_prediction_model_identity(pred_row)
        bundle, bg_data, _ = cls._resolve_model_for_version_and_key(
            model_version=model_version, model_key=model_key
        )

        existing_summary = dict(pred_row.explanation_summary or {})
        cached_lime = existing_summary.get("lime")

        if (
            not force_recompute
            and isinstance(cached_lime, dict)
            and all(Path(p).exists() for p in cached_lime.get("plots", {}).values())
        ):
            interp = existing_summary.get("lime_clinical_interpretation") or build_clinical_interpretation(
                positive_contributions=cached_lime["positive_contributions"],
                negative_contributions=cached_lime["negative_contributions"],
                predicted_risk_category=pred_row.risk_tier,
                model_probability=pred_row.risk_probability,
                method_name="LIME",
            )
            return LocalLIMEResponse(
                prediction_id=pred_row.id,
                patient_id=ext_pid,
                model_key=bundle["model_key"],
                model_name=bundle["model_name"],
                model_version=bundle["model_version"],
                num_samples_used=cached_lime["num_samples_used"],
                num_features_requested=cached_lime["num_features_requested"],
                model_probability=pred_row.risk_probability,
                predicted_risk_category=pred_row.risk_tier,
                local_surrogate_prediction=cached_lime["local_surrogate_prediction"],
                intercept=cached_lime["intercept"],
                local_fidelity_r2=cached_lime["local_fidelity_r2"],
                confidence_note=cached_lime["confidence_note"],
                most_influential_features=cached_lime["most_influential_features"],
                positive_contributions=cached_lime["positive_contributions"],
                negative_contributions=cached_lime["negative_contributions"],
                plots=cached_lime["plots"],
                clinical_interpretation=ClinicalInterpretationSchema(**interp),
                cache_hit=True,
            )

        out_dir = (
            Path(settings.xai_artifacts_dir)
            / str(bundle["model_version"])
            / "local"
            / f"prediction_{pred_row.id}"
        )
        feature_snapshot = dict(pred_row.feature_snapshot or {})
        prob = float(pred_row.risk_probability)
        risk_tier = str(pred_row.risk_tier)

        lime_res = await run_in_threadpool(
            compute_local_lime,
            bundle,
            bg_data,
            feature_snapshot,
            pred_row.id,
            prob,
            out_dir,
            num_features,
            num_samples,
        )
        interp = build_clinical_interpretation(
            positive_contributions=lime_res["positive_contributions"],
            negative_contributions=lime_res["negative_contributions"],
            predicted_risk_category=risk_tier,
            model_probability=prob,
            method_name="LIME",
        )

        existing_summary["lime"] = lime_res
        existing_summary["lime_clinical_interpretation"] = interp
        pred_row.explanation_summary = existing_summary
        flag_modified(pred_row, "explanation_summary")
        db.commit()

        return LocalLIMEResponse(
            prediction_id=pred_row.id,
            patient_id=ext_pid,
            model_key=bundle["model_key"],
            model_name=bundle["model_name"],
            model_version=bundle["model_version"],
            num_samples_used=lime_res["num_samples_used"],
            num_features_requested=lime_res["num_features_requested"],
            model_probability=prob,
            predicted_risk_category=risk_tier,
            local_surrogate_prediction=lime_res["local_surrogate_prediction"],
            intercept=lime_res["intercept"],
            local_fidelity_r2=lime_res["local_fidelity_r2"],
            confidence_note=lime_res["confidence_note"],
            most_influential_features=lime_res["most_influential_features"],
            positive_contributions=lime_res["positive_contributions"],
            negative_contributions=lime_res["negative_contributions"],
            plots=lime_res["plots"],
            clinical_interpretation=ClinicalInterpretationSchema(**interp),
            cache_hit=False,
        )

    @classmethod
    async def compare_explanations(
        cls,
        db: Session,
        prediction_id: int,
        top_k: int = 10,
    ) -> XAIComparisonResponse:
        """Compare SHAP and LIME explanations for the same prediction (computing if uncached)."""
        shap_resp = await cls.explain_shap_local(db=db, prediction_id=prediction_id, top_n=max(15, top_k))
        lime_resp = await cls.explain_lime_local(
            db=db, prediction_id=prediction_id, num_features=max(12, top_k)
        )

        pred_row, _ = cls._get_prediction_record(db, prediction_id)
        expl = pred_row.explanation_summary or {}
        shap_dict = expl["shap"]
        lime_dict = expl["lime"]

        comp = compare_shap_and_lime(shap_result=shap_dict, lime_result=lime_dict, top_k=top_k)
        combined_plots = {**shap_resp.plots, **lime_resp.plots}

        return XAIComparisonResponse(
            prediction_id=prediction_id,
            patient_id=shap_resp.patient_id,
            model_key=shap_resp.model_key,
            model_name=shap_resp.model_name,
            model_version=shap_resp.model_version,
            model_probability=shap_resp.model_probability,
            predicted_risk_category=shap_resp.predicted_risk_category,
            top_k=comp["top_k"],
            shap_top_features=comp["shap_top_features"],
            lime_top_features=comp["lime_top_features"],
            shared_top_features=comp["shared_top_features"],
            overlap_count=comp["overlap_count"],
            jaccard_similarity=comp["jaccard_similarity"],
            direction_agreement_rate=comp["direction_agreement_rate"],
            spearman_rank_correlation=comp["spearman_rank_correlation"],
            consistency_level=comp["consistency_level"],
            feature_comparison=comp["feature_comparison"],
            why_shap_and_lime_differ=comp["why_shap_and_lime_differ"],
            shap_clinical_interpretation=shap_resp.clinical_interpretation,
            lime_clinical_interpretation=lime_resp.clinical_interpretation,
            plots=combined_plots,
        )
