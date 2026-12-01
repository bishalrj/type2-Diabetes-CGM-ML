"""Synthetic CGM simulation control and streaming endpoints."""

from typing import Optional

from fastapi import APIRouter, Body, Depends, Query
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.sources import (
    SimulationConfigureRequest,
    SimulationReadingsResponse,
    SimulationStatusResponse,
)
from app.services.simulation_service import simulation_manager

router = APIRouter(prefix="/api/simulation", tags=["CGM Simulation Engine"])


@router.post(
    "/start",
    response_model=SimulationStatusResponse,
    summary="Start continuous synthetic CGM simulation",
    description=(
        "Starts the physiological CGM simulation engine at configurable interval and playback speed. "
        "All generated readings are tagged is_synthetic=true and never treated as confirmed diagnoses."
    ),
)
async def start_simulation(
    payload: Optional[SimulationConfigureRequest] = Body(default=None),
    db: Session = Depends(get_db),
) -> SimulationStatusResponse:
    """Start synthetic CGM simulation stream."""
    return await simulation_manager.start(db=db, cfg=payload)


@router.post(
    "/stop",
    response_model=SimulationStatusResponse,
    summary="Stop continuous synthetic CGM simulation",
)
async def stop_simulation() -> SimulationStatusResponse:
    """Stop active synthetic CGM simulation stream."""
    return await simulation_manager.stop()


@router.get(
    "/status",
    response_model=SimulationStatusResponse,
    summary="Get synthetic CGM simulation status",
)
def get_simulation_status() -> SimulationStatusResponse:
    """Return live status, configuration, and counters for the simulation engine."""
    return simulation_manager.get_status()


@router.get(
    "/readings",
    response_model=SimulationReadingsResponse,
    summary="Get simulated CGM readings in unified schema",
)
def get_simulation_readings(
    patient_id: Optional[str] = Query(default=None),
    limit: int = Query(default=200, ge=1, le=2000),
    db: Session = Depends(get_db),
) -> SimulationReadingsResponse:
    """Return simulated readings normalized into UnifiedCGMRecord."""
    return simulation_manager.get_readings(db=db, patient_id=patient_id, limit=limit)


@router.post(
    "/configure",
    response_model=SimulationStatusResponse,
    summary="Configure synthetic CGM simulation parameters",
    description=(
        "Configure interval (default 5 minutes), variability pattern, playback speed multiplier, "
        "missing-reading dropout rate, and sensor noise."
    ),
)
def configure_simulation(
    payload: SimulationConfigureRequest,
) -> SimulationStatusResponse:
    """Update simulation parameters."""
    return simulation_manager.configure(payload)
