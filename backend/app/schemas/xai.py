"""Pydantic schemas for SHAP, LIME, global explainability, and comparison endpoints."""

from typing import Any, Optional

from pydantic import BaseModel, Field


class ClinicalInterpretationSchema(BaseModel):
    """Non-causal, non-diagnostic plain-English explanation summary."""

    summary: str
    upward_score_associations: list[str]
    downward_score_associations: list[str]
    clinical_disclaimer: str
    non_causal_notice: str


class GlobalSHAPResponse(BaseModel):
    """Response returned by GET /api/xai/global."""

    model_key: str
    model_name: str
    model_version: str
    algorithm: str
    explainer_type: str
    samples_evaluated: int
    expected_base_value: float
    top_features: list[dict[str, Any]]
    all_features_count: int
    plots: dict[str, str]
    cache_hit: bool
    clinical_interpretation_note: str


class LocalSHAPRequest(BaseModel):
    """Optional request parameters for POST /api/xai/shap/{prediction_id}."""

    top_n: int = Field(default=15, ge=3, le=60)
    force_recompute: bool = False


class LocalSHAPResponse(BaseModel):
    """Response returned by POST /api/xai/shap/{prediction_id}."""

    prediction_id: int
    patient_id: str
    model_key: str
    model_name: str
    model_version: str
    method: str = "SHAP"
    explainer_type: str
    base_value: float
    shap_output_sum: float
    model_probability: float
    predicted_risk_category: str
    positive_contributions: list[dict[str, Any]]
    negative_contributions: list[dict[str, Any]]
    all_feature_contributions: list[dict[str, Any]]
    plots: dict[str, str]
    clinical_interpretation: ClinicalInterpretationSchema
    cache_hit: bool


class LocalLIMERequest(BaseModel):
    """Optional request parameters for POST /api/xai/lime/{prediction_id}."""

    num_features: Optional[int] = Field(default=None, ge=3, le=40)
    num_samples: Optional[int] = Field(default=None, ge=100, le=5000)
    force_recompute: bool = False


class LocalLIMEResponse(BaseModel):
    """Response returned by POST /api/xai/lime/{prediction_id}."""

    prediction_id: int
    patient_id: str
    model_key: str
    model_name: str
    model_version: str
    method: str = "LIME"
    num_samples_used: int
    num_features_requested: int
    model_probability: float
    predicted_risk_category: str
    local_surrogate_prediction: float
    intercept: float
    local_fidelity_r2: float
    confidence_note: str
    most_influential_features: list[dict[str, Any]]
    positive_contributions: list[dict[str, Any]]
    negative_contributions: list[dict[str, Any]]
    plots: dict[str, str]
    clinical_interpretation: ClinicalInterpretationSchema
    cache_hit: bool


class XAIComparisonResponse(BaseModel):
    """Response returned by GET /api/xai/comparison/{prediction_id}."""

    prediction_id: int
    patient_id: str
    model_key: str
    model_name: str
    model_version: str
    model_probability: float
    predicted_risk_category: str
    top_k: int
    shap_top_features: list[str]
    lime_top_features: list[str]
    shared_top_features: list[str]
    overlap_count: int
    jaccard_similarity: float
    direction_agreement_rate: float
    spearman_rank_correlation: Optional[float] = None
    consistency_level: str
    feature_comparison: list[dict[str, Any]]
    why_shap_and_lime_differ: list[str]
    shap_clinical_interpretation: ClinicalInterpretationSchema
    lime_clinical_interpretation: ClinicalInterpretationSchema
    plots: dict[str, str]
