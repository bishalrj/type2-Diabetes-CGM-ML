"""Pydantic schemas for ML prediction, model metadata, and evaluation metrics."""

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ClinicalFeaturesInput(BaseModel):
    """Optional clinical inputs for risk prediction (missing fields are never fabricated)."""

    age: Optional[int] = Field(default=None, ge=0, le=125)
    bmi: Optional[float] = Field(default=None, ge=8.0, le=90.0)
    hba1c_percent: Optional[float] = Field(default=None, ge=2.5, le=25.0)
    systolic_bp: Optional[float] = Field(default=None, ge=50.0, le=280.0)
    diastolic_bp: Optional[float] = Field(default=None, ge=30.0, le=180.0)
    family_history_diabetes: Optional[bool] = None
    hypertension_history: Optional[bool] = None
    gestational_diabetes_history: Optional[bool] = None
    fasting_glucose_mg_dl: Optional[float] = Field(default=None, ge=20.0, le=1000.0)


class InlineCGMPoint(BaseModel):
    """Inline CGM reading for direct prediction calls."""

    recorded_at: datetime
    glucose_mg_dl: float = Field(..., gt=0)
    source_device: str = "inline_api"
    is_simulated: bool = False


class PredictionRequest(BaseModel):
    """Request payload for POST /api/prediction/predict."""

    patient_id: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Patient identifier to load stored CGM readings & clinical measurements from DB.",
    )
    cgm_readings: Optional[list[InlineCGMPoint]] = Field(
        default=None,
        description="Optional inline CGM readings (used directly or merged if patient_id is omitted).",
    )
    clinical_features: Optional[ClinicalFeaturesInput] = Field(
        default=None,
        description="Optional clinical measurements overriding or supplementing stored patient records.",
    )
    model_version: Optional[str] = Field(
        default=None,
        description="Optional model version tag (defaults to active trained model).",
    )
    model_key: Optional[Literal["logistic_regression", "random_forest", "xgboost"]] = Field(
        default=None,
        description="Optional candidate model key within the selected version.",
    )
    persist_result: bool = Field(
        default=True,
        description="Persist prediction snapshot into prediction_history when patient_id is provided.",
    )


class WindowCoverageSchema(BaseModel):
    """Serialized coverage diagnostics for an observation window."""

    window_label: str
    window_hours: int
    actual_readings: int
    expected_readings: int
    inferred_interval_minutes: int
    coverage_pct: float
    missing_data_pct: float
    span_hours: float
    gap_count: int
    meets_min_coverage: bool
    has_morning_data: bool
    has_nighttime_data: bool
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None


class InputDataQualitySchema(BaseModel):
    """Input data quality and missingness summary returned with predictions."""

    quality_tier: Literal["sufficient", "partial", "insufficient"]
    is_simulated_input: bool
    coverage_24h: WindowCoverageSchema
    coverage_7d: WindowCoverageSchema
    provided_clinical_fields: list[str]
    missing_clinical_fields: list[str]
    warnings: list[str]


class RiskThresholdsSchema(BaseModel):
    """Configured probability stratification thresholds and documented limitations."""

    low_max: float
    high_min: float
    limitations: str


class PredictionResponse(BaseModel):
    """Response returned by POST /api/prediction/predict."""

    prediction_id: Optional[int] = None
    patient_id: Optional[str] = None
    predicted_risk_category: Literal["low", "moderate", "high"]
    predicted_class: str
    model_probability: float = Field(..., ge=0.0, le=1.0)
    model_name: str
    model_version: str
    algorithm: str
    prediction_scope: str
    calibration_disclaimer: str
    risk_thresholds: RiskThresholdsSchema
    input_data_quality: InputDataQualitySchema
    top_contributing_features: list[dict[str, Any]]
    extracted_features_snapshot: dict[str, Optional[float]]
    prediction_timestamp: datetime


class PredictionHistoryItem(BaseModel):
    """Serialized PredictionHistory row."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_id: str
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    predicted_class: str
    risk_probability: float
    risk_tier: str
    window_start: Optional[datetime] = None
    window_end: Optional[datetime] = None
    is_simulated_input: bool
    feature_snapshot: Optional[dict[str, Any]] = None
    explanation_summary: Optional[dict[str, Any]] = None
    predicted_at: datetime


class PredictionHistoryResponse(BaseModel):
    """Paginated response for GET /api/prediction/history."""

    total: int
    limit: int
    offset: int
    patient_id: Optional[str] = None
    predictions: list[PredictionHistoryItem]


class PredictionLatestResponse(BaseModel):
    """Response for GET /api/prediction/latest."""

    patient_id: Optional[str] = None
    count: int
    predictions: list[PredictionHistoryItem]


class ModelComparisonEntry(BaseModel):
    """Metrics and artifact details for one trained model candidate."""

    model_key: str
    display_name: str
    is_selected: bool
    metrics: dict[str, Any]
    cv_summary: dict[str, Any]
    hyperparameters: dict[str, Any]
    artifact_path: str


class ModelMetricsResponse(BaseModel):
    """Response returned by GET /api/model/metrics."""

    model_version: str
    selected_model_key: str
    selection_criterion: str
    trained_at: str
    dataset: dict[str, Any]
    models: dict[str, ModelComparisonEntry]
    plots: dict[str, str]
    research_constraints: dict[str, str]


class ModelInfoResponse(BaseModel):
    """Response returned by GET /api/model/info."""

    model_name: str
    model_version: str
    algorithm: str
    framework: str
    is_active: bool
    training_dataset: Optional[str] = None
    dataset_version: Optional[str] = None
    study_design: str
    prediction_scope: str
    explainability_method: Optional[str] = None
    feature_count: int
    feature_names: list[str]
    hyperparameters: Optional[dict[str, Any]] = None
    risk_thresholds: RiskThresholdsSchema
    artifact_path: Optional[str] = None
    trained_at: datetime
    research_constraints: dict[str, str]
