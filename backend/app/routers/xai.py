"""Explainable AI (SHAP & LIME) FastAPI router."""

from typing import Literal, Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.xai import (
    GlobalSHAPResponse,
    LocalLIMERequest,
    LocalLIMEResponse,
    LocalSHAPRequest,
    LocalSHAPResponse,
    XAIComparisonResponse,
)
from app.services.prediction_service import ModelArtifactNotFoundError
from app.services.xai_service import (
    MissingPredictionSnapshotError,
    PredictionNotFoundError,
    XAIService,
)

router = APIRouter(prefix="/api/xai", tags=["Explainable AI (SHAP & LIME)"])


@router.get(
    "/global",
    response_model=GlobalSHAPResponse,
    summary="Get global SHAP feature importance and summary plots",
    description=(
        "Returns cached (or freshly computed) global SHAP feature importances, learned "
        "direction patterns, and paths to summary bar and beeswarm plots."
    ),
)
async def get_global_xai(
    model_version: Optional[str] = Query(default=None),
    model_key: Optional[Literal["logistic_regression", "random_forest", "xgboost"]] = Query(
        default=None
    ),
    force_recompute: bool = Query(default=False),
) -> GlobalSHAPResponse:
    """Return global SHAP explanations for the active or specified model."""
    try:
        return await XAIService.get_global_explanation(
            model_version=model_version,
            model_key=model_key,
            force_recompute=force_recompute,
        )
    except ModelArtifactNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post(
    "/shap/{prediction_id}",
    response_model=LocalSHAPResponse,
    summary="Generate or retrieve local SHAP explanation for a prediction",
    description=(
        "Computes individual SHAP positive/negative feature attributions, generates waterfall, "
        "contribution bar, and force plots, and returns a non-causal clinical interpretation."
    ),
)
async def explain_prediction_shap(
    prediction_id: int,
    payload: Optional[LocalSHAPRequest] = Body(default=None),
    db: Session = Depends(get_db),
) -> LocalSHAPResponse:
    """Generate local SHAP explanation for a saved prediction_id."""
    req = payload or LocalSHAPRequest()
    try:
        return await XAIService.explain_shap_local(
            db=db,
            prediction_id=prediction_id,
            top_n=req.top_n,
            force_recompute=req.force_recompute,
        )
    except PredictionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except MissingPredictionSnapshotError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ModelArtifactNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@router.post(
    "/lime/{prediction_id}",
    response_model=LocalLIMEResponse,
    summary="Generate or retrieve local LIME explanation for a prediction",
    description=(
        "Runs LimeTabularExplainer over preprocessed model inputs with configurable perturbation "
        "sampling, returning local weights, fidelity R^2, LIME chart, and clinical interpretation."
    ),
)
async def explain_prediction_lime(
    prediction_id: int,
    payload: Optional[LocalLIMERequest] = Body(default=None),
    db: Session = Depends(get_db),
) -> LocalLIMEResponse:
    """Generate local LIME explanation for a saved prediction_id."""
    req = payload or LocalLIMERequest()
    try:
        return await XAIService.explain_lime_local(
            db=db,
            prediction_id=prediction_id,
            num_features=req.num_features,
            num_samples=req.num_samples,
            force_recompute=req.force_recompute,
        )
    except PredictionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except MissingPredictionSnapshotError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ModelArtifactNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@router.get(
    "/comparison/{prediction_id}",
    response_model=XAIComparisonResponse,
    summary="Compare SHAP and LIME explanations for a prediction",
    description=(
        "Compares top-K influential features, rank correlation, direction agreement, "
        "consistency level, and methodological differences between SHAP and LIME."
    ),
)
async def compare_prediction_xai(
    prediction_id: int,
    top_k: int = Query(default=10, ge=3, le=30),
    db: Session = Depends(get_db),
) -> XAIComparisonResponse:
    """Compare SHAP and LIME explanations for a saved prediction_id."""
    try:
        return await XAIService.compare_explanations(
            db=db,
            prediction_id=prediction_id,
            top_k=top_k,
        )
    except PredictionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except MissingPredictionSnapshotError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ModelArtifactNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
