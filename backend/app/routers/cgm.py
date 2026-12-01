"""CGM ingestion, query, synchronization, and status endpoints."""

from datetime import datetime
from typing import Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.cgm import (
    CGMHistoryResponse,
    CGMLatestResponse,
    CGMReadingsResponse,
    CGMStatusResponse,
    CGMSyncRequest,
    CGMSyncResponse,
    CGMUploadResponse,
)
from app.schemas.sources import SourceType, UnifiedReadingsResponse
from app.services.cgm_service import CGMService, PatientNotFoundError
from app.services.nightscout_service import (
    NightscoutAPIError,
    NightscoutConfigurationError,
    NightscoutService,
)

router = APIRouter(prefix="/api/cgm", tags=["CGM Data Pipeline"])


def get_nightscout_service() -> NightscoutService:
    """Dependency provider for NightscoutService (overridable in tests)."""
    return NightscoutService()


@router.post(
    "/upload",
    response_model=CGMUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and preprocess CGM dataset file",
    description=(
        "Ingests a CSV, TSV, or XLSX CGM file, applies patient-separated preprocessing "
        "(missing value filtering, deduplication, glucose bounds validation, chronological sorting, "
        "and gap detection), and persists valid readings."
    ),
)
async def upload_cgm_file(
    file: UploadFile = File(..., description="CGM CSV, TSV, or XLSX file."),
    patient_id: Optional[str] = Form(
        default=None,
        description="Fallback patient identifier if the uploaded file has no patient_id column.",
    ),
    source_device: str = Form(
        default="CSV-Upload",
        description="Fallback device/source identifier if not present in the file.",
    ),
    unit: Literal["mg/dL", "mmol/L"] = Form(
        default="mg/dL",
        description="Default glucose unit when the file does not include a unit column.",
    ),
    is_simulated: bool = Form(
        default=False,
        description="Mark uploaded CGM readings as simulated (never used as confirmed diagnosis).",
    ),
    db: Session = Depends(get_db),
) -> CGMUploadResponse:
    """Upload a CGM CSV/TSV/XLSX file and persist validated readings."""
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a filename.",
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded CGM file is empty.",
        )

    try:
        return CGMService.ingest_uploaded_file(
            db=db,
            file_bytes=file_bytes,
            filename=file.filename,
            default_patient_id=patient_id,
            source_device=source_device,
            default_unit=unit,
            is_simulated=is_simulated,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc


@router.get(
    "/readings",
    response_model=CGMReadingsResponse,
    summary="List CGM readings",
    description="Retrieve paginated CGM glucose readings filtered by patient, source, or time range.",
)
def list_cgm_readings(
    patient_id: Optional[str] = Query(default=None, description="Filter by patient identifier."),
    data_source: Optional[str] = Query(
        default=None, description="Filter by source ('csv', 'nightscout', 'simulated', 'clinical_dataset')."
    ),
    include_simulated: bool = Query(
        default=True, description="Whether to include simulated demo CGM readings."
    ),
    start_time: Optional[datetime] = Query(default=None, description="ISO-8601 start timestamp (UTC)."),
    end_time: Optional[datetime] = Query(default=None, description="ISO-8601 end timestamp (UTC)."),
    limit: int = Query(default=100, ge=1, le=2000),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> CGMReadingsResponse:
    """List CGM readings with filtering and pagination."""
    return CGMService.get_readings(
        db=db,
        patient_id=patient_id,
        data_source=data_source,
        include_simulated=include_simulated,
        start_time=start_time,
        end_time=end_time,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/latest",
    response_model=CGMLatestResponse,
    summary="Get latest CGM readings",
    description=(
        "Return the most recent CGM readings for a specified patient, "
        "or the latest reading per patient across the cohort."
    ),
)
def get_latest_cgm(
    patient_id: Optional[str] = Query(default=None, description="Optional patient identifier."),
    limit: int = Query(default=10, ge=1, le=200),
    include_simulated: bool = Query(default=True),
    db: Session = Depends(get_db),
) -> CGMLatestResponse:
    """Return latest CGM reading(s)."""
    return CGMService.get_latest_readings(
        db=db,
        patient_id=patient_id,
        limit=limit,
        include_simulated=include_simulated,
    )


@router.get(
    "/history",
    response_model=CGMHistoryResponse,
    summary="Get patient CGM history and glycemic summary",
    description=(
        "Return chronologically ordered CGM history for a single patient, including "
        "detected monitoring gaps and summary glycemic variability metrics."
    ),
)
def get_cgm_history(
    patient_id: str = Query(..., min_length=1, description="Patient identifier (required for patient-wise isolation)."),
    start_time: Optional[datetime] = Query(default=None),
    end_time: Optional[datetime] = Query(default=None),
    include_simulated: bool = Query(default=True),
    limit: int = Query(default=2000, ge=1, le=10000),
    db: Session = Depends(get_db),
) -> CGMHistoryResponse:
    """Return patient-wise CGM timeline, missing intervals, and glycemic metrics."""
    try:
        return CGMService.get_patient_history(
            db=db,
            patient_id=patient_id,
            start_time=start_time,
            end_time=end_time,
            include_simulated=include_simulated,
            limit=limit,
        )
    except PatientNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post(
    "/sync",
    response_model=CGMSyncResponse,
    summary="Sync CGM data from Nightscout or generate demo data",
    description=(
        "Fetch recent CGM entries from a configured Nightscout REST API (`mode='nightscout'`) "
        "or generate realistic simulated demonstration readings (`mode='simulated'`)."
    ),
)
async def sync_cgm_data(
    payload: CGMSyncRequest,
    db: Session = Depends(get_db),
    nightscout_service: NightscoutService = Depends(get_nightscout_service),
) -> CGMSyncResponse:
    """Synchronize CGM readings from Nightscout or run the CGM simulator."""
    try:
        return await CGMService.sync_cgm(
            db=db,
            request=payload,
            nightscout_service=nightscout_service,
        )
    except NightscoutConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except NightscoutAPIError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


@router.get(
    "/status",
    response_model=CGMStatusResponse,
    summary="Get CGM pipeline and Nightscout status",
    description="Return database health, CGM ingestion counts by source, and Nightscout connectivity status.",
)
async def get_cgm_status(
    check_nightscout: bool = Query(
        default=True,
        description="Whether to actively ping Nightscout `/api/v1/status.json` if configured.",
    ),
    db: Session = Depends(get_db),
    nightscout_service: NightscoutService = Depends(get_nightscout_service),
) -> CGMStatusResponse:
    """Return overall CGM pipeline and Nightscout connection status."""
    return await CGMService.get_status(
        db=db,
        nightscout_service=nightscout_service,
        check_nightscout=check_nightscout,
    )


@router.get(
    "/unified",
    response_model=UnifiedReadingsResponse,
    summary="Get unified CGM readings across all acquisition sources",
    description=(
        "Returns CGM readings normalized into the UnifiedCGMRecord schema "
        "(patient_id, timestamp, glucose_value, glucose_unit, source_type, dataset_id, is_synthetic)."
    ),
)
def get_unified_cgm_readings(
    source_type: Optional[SourceType] = Query(
        default=None,
        description="Filter by acquisition source ('public_dataset', 'nightscout', 'synthetic_simulation').",
    ),
    patient_id: Optional[str] = Query(default=None),
    dataset_id: Optional[str] = Query(default=None),
    limit: int = Query(default=200, ge=1, le=2000),
    db: Session = Depends(get_db),
) -> UnifiedReadingsResponse:
    """Return unified CGM records with source provenance."""
    return CGMService.get_unified_readings(
        db=db,
        source_type=source_type,
        patient_id=patient_id,
        dataset_id=dataset_id,
        limit=limit,
    )
