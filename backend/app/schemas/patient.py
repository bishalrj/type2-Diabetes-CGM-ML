"""Pydantic schemas for Patients and Clinical Measurements."""

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict


class ClinicalMeasurementRead(BaseModel):
    """Serialized confirmed clinical measurement."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    measured_at: Optional[datetime] = None
    dataset_name: Optional[str] = None
    bmi: Optional[float] = None
    hba1c_percent: Optional[float] = None
    fasting_glucose_mg_dl: Optional[float] = None
    postprandial_2h_glucose_mg_dl: Optional[float] = None
    fasting_insulin_uiu_ml: Optional[float] = None
    homa_ir: Optional[float] = None
    systolic_bp: Optional[float] = None
    diastolic_bp: Optional[float] = None
    total_cholesterol_mg_dl: Optional[float] = None
    triglycerides_mg_dl: Optional[float] = None
    hdl_mg_dl: Optional[float] = None
    ldl_mg_dl: Optional[float] = None
    diabetes_duration_years: Optional[float] = None
    confirmed_label: Optional[str] = None
    original_label_value: Optional[str] = None
    original_label_definition: Optional[str] = None
    is_confirmed_diagnosis: bool
    extra_measurements: Optional[dict[str, Any]] = None


class PatientRead(BaseModel):
    """Patient summary response schema."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    external_patient_id: str
    source_dataset: Optional[str] = None
    is_synthetic: bool
    age: Optional[int] = None
    sex: Optional[str] = None
    confirmed_diagnosis: Optional[str] = None
    original_label_definition: Optional[str] = None
    label_confirmed: bool
    created_at: datetime
    updated_at: datetime


class PatientDetailResponse(PatientRead):
    """Detailed patient record with clinical measurement summary and CGM count."""

    cgm_reading_count: int = 0
    clinical_measurements: list[ClinicalMeasurementRead] = []
