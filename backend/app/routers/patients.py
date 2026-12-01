"""Patient inspection endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.cgm_reading import CGMReading
from app.models.patient import Patient
from app.schemas.patient import ClinicalMeasurementRead, PatientDetailResponse, PatientRead

router = APIRouter(prefix="/api/patients", tags=["Patients"])


@router.get(
    "",
    response_model=list[PatientRead],
    summary="List registered patients and research subjects",
)
def list_patients(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[PatientRead]:
    """Return patients ordered by most recently updated."""
    patients = (
        db.query(Patient).order_by(Patient.updated_at.desc()).offset(offset).limit(limit).all()
    )
    return [PatientRead.model_validate(p) for p in patients]


@router.get(
    "/{patient_id}",
    response_model=PatientDetailResponse,
    summary="Get patient profile and confirmed clinical measurements",
)
def get_patient_detail(
    patient_id: str,
    db: Session = Depends(get_db),
) -> PatientDetailResponse:
    """Return patient details, CGM reading count, and clinical measurements."""
    patient = (
        db.query(Patient).filter(Patient.external_patient_id == patient_id).one_or_none()
    )
    if patient is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patient '{patient_id}' was not found.",
        )

    cgm_count = (
        db.query(func.count(CGMReading.id))
        .filter(CGMReading.patient_id == patient.id)
        .scalar()
        or 0
    )

    return PatientDetailResponse(
        id=patient.id,
        external_patient_id=patient.external_patient_id,
        source_dataset=patient.source_dataset,
        is_synthetic=patient.is_synthetic,
        age=patient.age,
        sex=patient.sex,
        confirmed_diagnosis=patient.confirmed_diagnosis,
        original_label_definition=patient.original_label_definition,
        label_confirmed=patient.label_confirmed,
        created_at=patient.created_at,
        updated_at=patient.updated_at,
        cgm_reading_count=int(cgm_count),
        clinical_measurements=[
            ClinicalMeasurementRead.model_validate(cm) for cm in patient.clinical_measurements
        ],
    )
