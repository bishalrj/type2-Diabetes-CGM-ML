"""Risk prediction engine, artifact loading, and model metadata inspection service."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

import joblib
import pandas as pd
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.config import get_settings
from app.ml.feature_engineering import ALL_MODEL_FEATURE_NAMES, CGMFeatureExtractor
from app.ml.visualizer import extract_top_feature_drivers
from app.models.cgm_reading import CGMReading
from app.models.clinical_measurement import ClinicalMeasurement
from app.models.model_metadata import ModelMetadata
from app.models.patient import Patient
from app.models.prediction_history import PredictionHistory
from app.schemas.prediction import (
    InputDataQualitySchema,
    ModelComparisonEntry,
    ModelInfoResponse,
    ModelMetricsResponse,
    PredictionHistoryItem,
    PredictionHistoryResponse,
    PredictionLatestResponse,
    PredictionRequest,
    PredictionResponse,
    RiskThresholdsSchema,
    WindowCoverageSchema,
)
from app.services.preprocessing import CGMPreprocessor
from app.utils.datetime_utils import ensure_utc

logger = logging.getLogger(__name__)

CALIBRATION_DISCLAIMER = (
    "Model probability is an uncalibrated algorithmic score learned from a cross-sectional "
    "cohort and must NOT be interpreted as a validated individual clinical probability of "
    "developing future Type-2 Diabetes. Confirmed clinical diagnosis requires HbA1c, fasting "
    "plasma glucose, or OGTT testing."
)

THRESHOLD_LIMITATIONS = (
    "Configurable cutoffs partition the raw model score into exploratory risk tiers only; "
    "optimal operating thresholds depend on clinical setting, target prevalence, and external calibration."
)


class ModelArtifactNotFoundError(FileNotFoundError):
    """Raised when no trained model artifact or manifest can be located."""


class PredictionInputError(ValueError):
    """Raised when prediction inputs are missing or invalid."""


class PredictionService:
    """Orchestrates feature extraction, model inference, and prediction history persistence."""

    @staticmethod
    def _find_latest_manifest_path(model_version: Optional[str] = None) -> Path:
        settings = get_settings()
        root = Path(settings.model_artifacts_dir)
        if not root.exists():
            raise ModelArtifactNotFoundError(
                f"Model artifacts directory '{root}' does not exist. Run training first."
            )

        if model_version:
            candidate = root / model_version / "manifest.json"
            if not candidate.exists():
                raise ModelArtifactNotFoundError(
                    f"Model manifest not found for version '{model_version}' at '{candidate}'."
                )
            return candidate

        manifests = sorted(
            root.glob("*/manifest.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not manifests:
            raise ModelArtifactNotFoundError(
                f"No trained model manifests found under '{root}'. Run `python -m app.ml.trainer`."
            )
        return manifests[0]

    @classmethod
    def _load_manifest(cls, model_version: Optional[str] = None) -> dict[str, Any]:
        manifest_path = cls._find_latest_manifest_path(model_version=model_version)
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    @classmethod
    def _resolve_artifact_bundle(
        cls,
        db: Session,
        model_version: Optional[str] = None,
        model_key: Optional[str] = None,
    ) -> tuple[dict[str, Any], Optional[ModelMetadata]]:
        """Resolve serialized joblib bundle from active ModelMetadata or manifest fallback."""
        db_model: Optional[ModelMetadata] = None

        query = db.query(ModelMetadata)
        if model_version:
            query = query.filter(ModelMetadata.model_version == model_version)
        if model_key:
            query = query.filter(ModelMetadata.model_name == f"t2d_cgm_{model_key}")
        elif not model_version:
            query = query.filter(ModelMetadata.is_active.is_(True))

        db_model = query.order_by(ModelMetadata.trained_at.desc()).first()

        if db_model and db_model.artifact_path and Path(db_model.artifact_path).exists():
            bundle = joblib.load(db_model.artifact_path)
            return bundle, db_model

        manifest = cls._load_manifest(model_version=model_version)
        chosen_key = model_key or manifest["selected_model_key"]
        model_entry = manifest["models"].get(chosen_key)
        if not model_entry:
            raise ModelArtifactNotFoundError(
                f"Model key '{chosen_key}' not present in manifest version '{manifest['model_version']}'."
            )
        artifact_path = Path(model_entry["artifact_path"])
        if not artifact_path.exists():
            raise ModelArtifactNotFoundError(f"Serialized model file not found: '{artifact_path}'.")
        bundle = joblib.load(artifact_path)
        return bundle, db_model

    @staticmethod
    def _categorize_probability(prob: float, low_max: float, high_min: float) -> Literal["low", "moderate", "high"]:
        if prob < low_max:
            return "low"
        if prob < high_min:
            return "moderate"
        return "high"

    @classmethod
    def predict(cls, db: Session, request: PredictionRequest) -> PredictionResponse:
        """
        Extract 24h/7d CGM and optional clinical features, score with the trained ML pipeline,
        and persist prediction snapshot with full data quality and research disclaimers.
        """
        settings = get_settings()
        patient: Optional[Patient] = None
        is_simulated_input = False

        raw_readings: list[dict[str, Any]] = []
        stored_clinical: dict[str, Any] = {}

        if request.patient_id:
            patient = (
                db.query(Patient)
                .filter(Patient.external_patient_id == request.patient_id)
                .one_or_none()
            )
            if patient is not None:
                is_simulated_input = bool(patient.is_synthetic)
                db_readings = (
                    db.query(CGMReading)
                    .filter(CGMReading.patient_id == patient.id, CGMReading.is_valid.is_(True))
                    .order_by(CGMReading.recorded_at.asc())
                    .all()
                )
                if db_readings:
                    is_simulated_input = is_simulated_input or any(r.is_simulated for r in db_readings)
                    raw_readings.extend(
                        {
                            "patient_id": patient.external_patient_id,
                            "recorded_at": ensure_utc(r.recorded_at),
                            "glucose_mg_dl": r.glucose_mg_dl,
                            "source_device": r.source_device,
                            "data_source": r.data_source,
                            "is_simulated": r.is_simulated,
                        }
                        for r in db_readings
                    )

                latest_clin = (
                    db.query(ClinicalMeasurement)
                    .filter(ClinicalMeasurement.patient_id == patient.id)
                    .order_by(ClinicalMeasurement.id.desc())
                    .first()
                )
                extra = (latest_clin.extra_measurements or {}) if latest_clin else {}
                stored_clinical = {
                    "age": patient.age,
                    "bmi": latest_clin.bmi if latest_clin else None,
                    "hba1c_percent": latest_clin.hba1c_percent if latest_clin else None,
                    "systolic_bp": latest_clin.systolic_bp if latest_clin else None,
                    "diastolic_bp": latest_clin.diastolic_bp if latest_clin else None,
                    "family_history_diabetes": extra.get("family_history_diabetes"),
                    "hypertension_history": extra.get("hypertension_history"),
                    "gestational_diabetes_history": extra.get("gestational_diabetes_history"),
                    "fasting_glucose_mg_dl": latest_clin.fasting_glucose_mg_dl if latest_clin else None,
                }

        if request.cgm_readings:
            is_simulated_input = is_simulated_input or any(
                pt.is_simulated for pt in request.cgm_readings
            )
            for pt in request.cgm_readings:
                raw_readings.append(
                    {
                        "patient_id": request.patient_id or "inline_subject",
                        "recorded_at": ensure_utc(pt.recorded_at),
                        "glucose_mg_dl": pt.glucose_mg_dl,
                        "source_device": pt.source_device,
                        "data_source": "inline_api",
                        "is_simulated": pt.is_simulated,
                    }
                )

        if not raw_readings:
            raise PredictionInputError(
                "No valid CGM readings available. Provide inline `cgm_readings` or a `patient_id` "
                "with ingested CGM history."
            )

        # Preprocess incoming readings cleanly to enforce bounds, deduplication, and sorting
        preprocessor = CGMPreprocessor()
        preprocessed = preprocessor.preprocess_records(
            raw_readings,
            default_patient_id=request.patient_id or "inline_subject",
        )
        if not preprocessed.clean_records:
            raise PredictionInputError(
                "All provided CGM readings failed validation (missing, out-of-range, or invalid timestamps)."
            )

        # Merge stored clinical measurements with explicit request overrides (never invent missing ones)
        merged_clinical = dict(stored_clinical)
        if request.clinical_features is not None:
            for k, v in request.clinical_features.model_dump().items():
                if v is not None:
                    merged_clinical[k] = v

        extractor = CGMFeatureExtractor()
        feat_result = extractor.extract_patient_features(
            readings=preprocessed.clean_records,
            clinical_inputs=merged_clinical,
        )

        if is_simulated_input:
            feat_result.warnings.append(
                "Input includes simulated CGM readings; output is for demonstration only and not clinical decision-making."
            )

        bundle, db_model = cls._resolve_artifact_bundle(
            db=db,
            model_version=request.model_version,
            model_key=request.model_key,
        )
        pipeline = bundle["pipeline"]
        feature_names: list[str] = bundle.get("feature_names", ALL_MODEL_FEATURE_NAMES)

        X_row = pd.DataFrame(
            [[feat_result.features.get(col) for col in feature_names]],
            columns=feature_names,
            dtype=float,
        )
        prob = float(pipeline.predict_proba(X_row)[0, 1])
        prob = round(min(max(prob, 0.0), 1.0), 4)

        low_max = settings.risk_threshold_low
        high_min = settings.risk_threshold_high
        risk_tier = cls._categorize_probability(prob, low_max, high_min)
        predicted_class = (
            "Elevated_Dysglycemia_Pattern"
            if risk_tier == "high"
            else ("Borderline_Dysglycemia_Pattern" if risk_tier == "moderate" else "Normoglycemic_Pattern")
        )

        top_drivers = extract_top_feature_drivers(
            pipeline=pipeline,
            base_feature_names=feature_names,
            sample_features=feat_result.features,
            top_n=8,
        )

        now_utc = datetime.now(timezone.utc)
        prediction_id: Optional[int] = None

        if request.persist_result and request.patient_id:
            if patient is None:
                patient = Patient(
                    external_patient_id=request.patient_id,
                    source_dataset="prediction_inline",
                    is_synthetic=is_simulated_input,
                    label_confirmed=False,
                )
                db.add(patient)
                db.flush()

            hist_row = PredictionHistory(
                patient_id=patient.id,
                model_id=db_model.id if db_model else None,
                predicted_class=predicted_class,
                risk_probability=prob,
                risk_tier=risk_tier,
                window_start=feat_result.coverage_24h.start_time,
                window_end=feat_result.coverage_24h.end_time,
                feature_snapshot=feat_result.features,
                explanation_summary={
                    "model_key": bundle["model_key"],
                    "model_name": bundle["model_name"],
                    "model_version": bundle["model_version"],
                    "top_contributing_features": top_drivers,
                    "quality_tier": feat_result.quality_tier,
                },
                is_simulated_input=is_simulated_input,
                predicted_at=now_utc,
            )
            db.add(hist_row)
            db.commit()
            db.refresh(hist_row)
            prediction_id = hist_row.id

        return PredictionResponse(
            prediction_id=prediction_id,
            patient_id=request.patient_id,
            predicted_risk_category=risk_tier,
            predicted_class=predicted_class,
            model_probability=prob,
            model_name=bundle["model_name"],
            model_version=bundle["model_version"],
            algorithm=bundle["algorithm"],
            prediction_scope=bundle.get(
                "prediction_scope",
                "classification_of_existing_glycemic_status",
            ),
            calibration_disclaimer=CALIBRATION_DISCLAIMER,
            risk_thresholds=RiskThresholdsSchema(
                low_max=low_max,
                high_min=high_min,
                limitations=THRESHOLD_LIMITATIONS,
            ),
            input_data_quality=InputDataQualitySchema(
                quality_tier=feat_result.quality_tier,
                is_simulated_input=is_simulated_input,
                coverage_24h=WindowCoverageSchema(**feat_result.coverage_24h.to_dict()),
                coverage_7d=WindowCoverageSchema(**feat_result.coverage_7d.to_dict()),
                provided_clinical_fields=feat_result.provided_clinical_fields,
                missing_clinical_fields=feat_result.missing_clinical_fields,
                warnings=feat_result.warnings,
            ),
            top_contributing_features=top_drivers,
            extracted_features_snapshot=feat_result.features,
            prediction_timestamp=now_utc,
        )

    @staticmethod
    def _to_history_item(row: PredictionHistory, ext_pid: str) -> PredictionHistoryItem:
        expl = row.explanation_summary or {}
        model_name = row.model.model_name if row.model else expl.get("model_name")
        model_version = row.model.model_version if row.model else expl.get("model_version")
        return PredictionHistoryItem(
            id=row.id,
            patient_id=ext_pid,
            model_name=model_name,
            model_version=model_version,
            predicted_class=row.predicted_class,
            risk_probability=row.risk_probability,
            risk_tier=row.risk_tier,
            window_start=ensure_utc(row.window_start) if row.window_start else None,
            window_end=ensure_utc(row.window_end) if row.window_end else None,
            is_simulated_input=row.is_simulated_input,
            feature_snapshot=row.feature_snapshot,
            explanation_summary=row.explanation_summary,
            predicted_at=ensure_utc(row.predicted_at),
        )

    @classmethod
    def get_history(
        cls,
        db: Session,
        patient_id: Optional[str] = None,
        risk_tier: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> PredictionHistoryResponse:
        """Return paginated prediction history filtered by patient or risk tier."""
        query = db.query(PredictionHistory, Patient.external_patient_id).join(
            Patient, PredictionHistory.patient_id == Patient.id
        )
        if patient_id:
            query = query.filter(Patient.external_patient_id == patient_id)
        if risk_tier:
            query = query.filter(PredictionHistory.risk_tier == risk_tier)

        total = query.count()
        rows = (
            query.order_by(PredictionHistory.predicted_at.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )
        items = [cls._to_history_item(r, ext_pid) for r, ext_pid in rows]
        return PredictionHistoryResponse(
            total=total,
            limit=limit,
            offset=offset,
            patient_id=patient_id,
            predictions=items,
        )

    @classmethod
    def get_latest(
        cls,
        db: Session,
        patient_id: Optional[str] = None,
        limit: int = 10,
    ) -> PredictionLatestResponse:
        """Return latest prediction(s) for one patient or most recent per patient."""
        if patient_id:
            rows = (
                db.query(PredictionHistory, Patient.external_patient_id)
                .join(Patient, PredictionHistory.patient_id == Patient.id)
                .filter(Patient.external_patient_id == patient_id)
                .order_by(PredictionHistory.predicted_at.desc())
                .limit(limit)
                .all()
            )
            items = [cls._to_history_item(r, ext_pid) for r, ext_pid in rows]
            return PredictionLatestResponse(
                patient_id=patient_id, count=len(items), predictions=items
            )

        subq = (
            db.query(
                PredictionHistory.patient_id.label("pid"),
                func.max(PredictionHistory.predicted_at).label("max_ts"),
            )
            .group_by(PredictionHistory.patient_id)
            .subquery()
        )
        rows = (
            db.query(PredictionHistory, Patient.external_patient_id)
            .join(Patient, PredictionHistory.patient_id == Patient.id)
            .join(
                subq,
                (PredictionHistory.patient_id == subq.c.pid)
                & (PredictionHistory.predicted_at == subq.c.max_ts),
            )
            .order_by(PredictionHistory.predicted_at.desc())
            .limit(limit)
            .all()
        )
        items = [cls._to_history_item(r, ext_pid) for r, ext_pid in rows]
        return PredictionLatestResponse(patient_id=None, count=len(items), predictions=items)

    @classmethod
    def get_model_metrics(cls, model_version: Optional[str] = None) -> ModelMetricsResponse:
        """Return comparative evaluation metrics, CV summaries, and plot artifact paths."""
        manifest = cls._load_manifest(model_version=model_version)
        models_typed = {
            k: ModelComparisonEntry(model_key=k, **v)
            for k, v in manifest["models"].items()
        }
        return ModelMetricsResponse(
            model_version=manifest["model_version"],
            selected_model_key=manifest["selected_model_key"],
            selection_criterion=manifest["selection_criterion"],
            trained_at=manifest["trained_at"],
            dataset=manifest["dataset"],
            models=models_typed,
            plots=manifest["plots"],
            research_constraints=manifest["research_constraints"],
        )

    @classmethod
    def get_model_info(
        cls,
        db: Session,
        model_version: Optional[str] = None,
    ) -> ModelInfoResponse:
        """Return active model metadata, feature schema, thresholds, and research disclaimers."""
        settings = get_settings()
        bundle, db_model = cls._resolve_artifact_bundle(db=db, model_version=model_version)
        manifest = cls._load_manifest(model_version=bundle.get("model_version"))

        selected_key = bundle["model_key"]
        manifest_entry = manifest["models"].get(selected_key, {})
        dataset_meta = manifest.get("dataset", {})

        trained_at = (
            ensure_utc(db_model.trained_at)
            if db_model is not None
            else datetime.fromisoformat(manifest["trained_at"])
        )

        return ModelInfoResponse(
            model_name=bundle["model_name"],
            model_version=bundle["model_version"],
            algorithm=bundle["algorithm"],
            framework=db_model.framework if db_model else "scikit-learn / xgboost",
            is_active=db_model.is_active if db_model else True,
            training_dataset=db_model.training_dataset if db_model else dataset_meta.get("dataset_name"),
            dataset_version=dataset_meta.get("dataset_version"),
            study_design=dataset_meta.get("study_design", "cross_sectional"),
            prediction_scope=dataset_meta.get(
                "prediction_scope",
                "classification_of_existing_glycemic_status",
            ),
            explainability_method=(
                db_model.explainability_method
                if db_model
                else "ModelFeatureImportance + CoefficientMagnitude"
            ),
            feature_count=len(bundle["feature_names"]),
            feature_names=bundle["feature_names"],
            hyperparameters=(
                db_model.hyperparameters
                if db_model
                else manifest_entry.get("hyperparameters")
            ),
            risk_thresholds=RiskThresholdsSchema(
                low_max=settings.risk_threshold_low,
                high_min=settings.risk_threshold_high,
                limitations=THRESHOLD_LIMITATIONS,
            ),
            artifact_path=(
                db_model.artifact_path if db_model else manifest_entry.get("artifact_path")
            ),
            trained_at=trained_at,
            research_constraints=manifest["research_constraints"],
        )
