"""Prediction endpoints for Type-2 Diabetes CGM risk scoring and history."""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.prediction import (
    PredictionHistoryResponse,
    PredictionLatestResponse,
    PredictionRequest,
    PredictionResponse,
)
from app.services.prediction_service import (
    ModelArtifactNotFoundError,
    PredictionInputError,
    PredictionService,
)

router = APIRouter(prefix="/api/prediction", tags=["Risk Prediction"])


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Run CGM + clinical ML risk prediction",
    description=(
        "Extracts 24-hour and 7-day CGM features plus optional clinical inputs (without inventing "
        "missing clinical measurements), scores with the active trained pipeline, and returns "
        "risk category, raw model score, data quality diagnostics, and calibration disclaimers."
    ),
)
def predict_risk(
    payload: PredictionRequest,
    db: Session = Depends(get_db),
) -> PredictionResponse:
    """Predict glycemic risk signal from CGM readings and optional clinical measurements."""
    try:
        return PredictionService.predict(db=db, request=payload)
    except PredictionInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ModelArtifactNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.get(
    "/history",
    response_model=PredictionHistoryResponse,
    summary="List prediction history",
    description="Retrieve historical prediction records filtered by patient_id or risk_tier.",
)
def get_prediction_history(
    patient_id: Optional[str] = Query(default=None),
    risk_tier: Optional[str] = Query(default=None, description="Filter by 'low', 'moderate', or 'high'."),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> PredictionHistoryResponse:
    """Return paginated prediction history."""
    return PredictionService.get_history(
        db=db,
        patient_id=patient_id,
        risk_tier=risk_tier,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/latest",
    response_model=PredictionLatestResponse,
    summary="Get latest predictions",
    description="Return the most recent predictions for a patient or latest per patient.",
)
def get_latest_predictions(
    patient_id: Optional[str] = Query(default=None),
    limit: int = Query(default=10, ge=1, le=200),
    db: Session = Depends(get_db),
) -> PredictionLatestResponse:
    """Return latest prediction records."""
    return PredictionService.get_latest(db=db, patient_id=patient_id, limit=limit)
