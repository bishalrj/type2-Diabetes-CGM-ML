"""Model metadata and comparative evaluation endpoints."""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.prediction import ModelInfoResponse, ModelMetricsResponse
from app.services.prediction_service import ModelArtifactNotFoundError, PredictionService

router = APIRouter(prefix="/api/model", tags=["ML Models & Evaluation"])


@router.get(
    "/metrics",
    response_model=ModelMetricsResponse,
    summary="Get comparative ML evaluation metrics and plot paths",
    description=(
        "Return accuracy, precision, recall, F1-score, ROC-AUC, PR-AUC, specificity, "
        "Brier score, confusion matrices, CV summaries, and saved evaluation plot paths "
        "for Logistic Regression, Random Forest, and XGBoost."
    ),
)
def get_model_metrics(
    model_version: Optional[str] = Query(
        default=None, description="Optional model version tag; defaults to latest trained manifest."
    ),
) -> ModelMetricsResponse:
    """Return comparative evaluation metrics for trained models."""
    try:
        return PredictionService.get_model_metrics(model_version=model_version)
    except ModelArtifactNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/info",
    response_model=ModelInfoResponse,
    summary="Get active ML model metadata and research constraints",
    description=(
        "Return active model name, version, algorithm, feature schema, dataset version, "
        "risk thresholds, and cross-sectional vs prospective study disclaimers."
    ),
)
def get_model_info(
    model_version: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
) -> ModelInfoResponse:
    """Return active model info and metadata."""
    try:
        return PredictionService.get_model_info(db=db, model_version=model_version)
    except ModelArtifactNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
