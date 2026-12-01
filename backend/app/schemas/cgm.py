"""Pydantic schemas for CGM readings, preprocessing reports, and API responses."""

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class CGMReadingCreate(BaseModel):
    """Input schema for a single CGM reading."""

    patient_id: str = Field(..., min_length=1, max_length=128)
    recorded_at: datetime
    glucose_mg_dl: float
    source_device: str = Field(default="unknown", max_length=128)
    data_source: str = Field(default="csv", max_length=64)
    raw_glucose_value: Optional[float] = None
    raw_unit: str = Field(default="mg/dL", max_length=16)
    trend_direction: Optional[str] = None
    trend_arrow: Optional[str] = None
    is_simulated: bool = False


class CGMReadingRead(BaseModel):
    """Serialized CGM reading returned by API endpoints."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_id: str
    recorded_at: datetime
    glucose_mg_dl: float
    raw_glucose_value: Optional[float] = None
    raw_unit: str
    source_device: str
    data_source: str
    trend_direction: Optional[str] = None
    trend_arrow: Optional[str] = None
    is_simulated: bool
    is_valid: bool
    quality_flags: Optional[list[str] | dict[str, Any]] = None
    ingestion_batch_id: Optional[str] = None
    created_at: datetime


class CGMGapInterval(BaseModel):
    """Represents a detected missing monitoring interval for a patient."""

    patient_id: str
    gap_start: datetime
    gap_end: datetime
    duration_minutes: float
    expected_interval_minutes: int


class PatientPreprocessingStats(BaseModel):
    """Per-patient preprocessing audit summary."""

    patient_id: str
    raw_records: int
    valid_records: int
    missing_values_dropped: int
    invalid_timestamps_dropped: int
    invalid_glucose_dropped: int
    duplicates_removed: int
    irregular_intervals_flagged: int
    missing_intervals_detected: int
    gaps: list[CGMGapInterval] = Field(default_factory=list)
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None


class CGMPreprocessingReport(BaseModel):
    """Complete preprocessing audit report across all patients in an ingestion batch."""

    total_raw_records: int
    total_valid_records: int
    total_missing_values_dropped: int
    total_invalid_timestamps_dropped: int
    total_invalid_glucose_dropped: int
    total_duplicates_removed: int
    total_irregular_intervals_flagged: int
    total_missing_intervals_detected: int
    patients_processed: list[str]
    per_patient_stats: list[PatientPreprocessingStats]
    warnings: list[str] = Field(default_factory=list)


class CGMUploadResponse(BaseModel):
    """Response returned by POST /api/cgm/upload."""

    status: str
    batch_id: str
    filename: str
    records_persisted: int
    records_skipped_existing: int
    preprocessing_report: CGMPreprocessingReport


class CGMReadingsResponse(BaseModel):
    """Paginated CGM readings response returned by GET /api/cgm/readings."""

    total: int
    limit: int
    offset: int
    patient_id: Optional[str] = None
    readings: list[CGMReadingRead]


class CGMLatestResponse(BaseModel):
    """Latest CGM reading(s) response returned by GET /api/cgm/latest."""

    patient_id: Optional[str] = None
    count: int
    readings: list[CGMReadingRead]


class GlycemicMetricsSummary(BaseModel):
    """Summary glycemic variability metrics computed from valid CGM readings."""

    reading_count: int
    mean_mg_dl: Optional[float] = None
    std_mg_dl: Optional[float] = None
    cv_percent: Optional[float] = None
    min_mg_dl: Optional[float] = None
    max_mg_dl: Optional[float] = None
    time_in_range_70_180_pct: Optional[float] = None
    time_below_70_pct: Optional[float] = None
    time_above_180_pct: Optional[float] = None
    estimated_gmi_percent: Optional[float] = None
    j_index: Optional[float] = None
    scaled_mean_zscore_ready: bool = False


class CGMHistoryResponse(BaseModel):
    """Patient-separated CGM history with gap detection and glycemic summary."""

    patient_id: str
    total_readings: int
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    missing_intervals: list[CGMGapInterval] = Field(default_factory=list)
    metrics: GlycemicMetricsSummary
    readings: list[CGMReadingRead]


class CGMSyncRequest(BaseModel):
    """Request payload for POST /api/cgm/sync."""

    mode: Literal["nightscout", "simulated"] = "nightscout"
    patient_id: str = Field(
        default="nightscout_patient_01",
        min_length=1,
        max_length=128,
        description="Target patient identifier for synced CGM readings.",
    )
    count: int = Field(default=288, ge=1, le=5000)
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    source_device: Optional[str] = None
    profile: Literal["normoglycemic", "prediabetic", "t2dm_early"] = Field(
        default="prediabetic",
        description="Simulation glycemic profile when mode='simulated'. Never treated as a confirmed diagnosis.",
    )
    seed: Optional[int] = Field(default=None, description="Optional RNG seed for reproducible demos.")


class CGMSyncResponse(BaseModel):
    """Response returned by POST /api/cgm/sync."""

    status: str
    mode: str
    patient_id: str
    batch_id: str
    is_simulated: bool
    note: str
    records_fetched: int
    records_persisted: int
    records_skipped_existing: int
    preprocessing_report: CGMPreprocessingReport


class CGMStatusResponse(BaseModel):
    """System, Nightscout connectivity, and CGM data ingestion status."""

    service_status: str
    database_connected: bool
    total_patients: int
    total_cgm_readings: int
    real_cgm_readings: int
    simulated_cgm_readings: int
    latest_reading_at: Optional[datetime] = None
    nightscout_configured: bool
    nightscout_reachable: Optional[bool] = None
    nightscout_status_message: str
    sources_breakdown: dict[str, int]
