"""Pydantic schemas for unified multi-source CGM records, provenance, and simulation control."""

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


SourceType = Literal["public_dataset", "nightscout", "synthetic_simulation"]
VariabilityPattern = Literal[
    "normoglycemic",
    "prediabetic",
    "t2dm_early",
    "high_variability",
]


class UnifiedCGMRecord(BaseModel):
    """Unified normalized CGM schema across public datasets, Nightscout, and synthetic simulation."""

    patient_id: str = Field(..., min_length=1, max_length=128)
    timestamp: datetime
    glucose_value: float = Field(..., gt=0)
    glucose_unit: str = Field(default="mg/dL")
    source_type: SourceType
    dataset_id: str = Field(..., min_length=1, max_length=128)
    is_synthetic: bool

    # Preserved optional metadata & provenance
    original_timestamp: Optional[str] = None
    source_device: Optional[str] = None
    trend_direction: Optional[str] = None
    trend_arrow: Optional[str] = None
    provenance: Optional[dict[str, Any]] = None


class UnifiedReadingsResponse(BaseModel):
    """Response returning unified CGM records across one or all acquisition sources."""

    total: int
    source_type: Optional[SourceType] = None
    dataset_id: Optional[str] = None
    patient_id: Optional[str] = None
    readings: list[UnifiedCGMRecord]


class SimulationConfigureRequest(BaseModel):
    """Configuration payload for POST /api/simulation/configure and /start."""

    patient_id: str = Field(default="sim_stream_01", min_length=1, max_length=128)
    interval_minutes: int = Field(default=5, ge=1, le=60)
    variability_pattern: VariabilityPattern = "prediabetic"
    speed_multiplier: float = Field(
        default=300.0,
        ge=1.0,
        le=3600.0,
        description="Simulation speedup factor (e.g., 300x emits one 5-min reading every 1.0 second).",
    )
    missing_rate: float = Field(
        default=0.03,
        ge=0.0,
        le=0.5,
        description="Probability of skipping a reading to simulate real-world sensor dropouts.",
    )
    noise_sd: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=30.0,
        description="Optional sensor noise standard deviation (mg/dL).",
    )
    seed_history_count: int = Field(
        default=36,
        ge=0,
        le=576,
        description="Initial historical readings generated immediately upon start.",
    )
    seed: Optional[int] = 42


class SimulationStatusResponse(BaseModel):
    """Live status returned by GET /api/simulation/status and start/stop/configure."""

    is_running: bool
    patient_id: str
    dataset_id: str
    source_type: Literal["synthetic_simulation"] = "synthetic_simulation"
    is_synthetic: Literal[True] = True
    variability_pattern: VariabilityPattern
    interval_minutes: int
    speed_multiplier: float
    tick_interval_seconds: float
    missing_rate: float
    noise_sd: Optional[float] = None
    readings_generated: int
    readings_dropped_simulated_gap: int
    started_at: Optional[datetime] = None
    last_reading_at: Optional[datetime] = None
    latest_glucose_mg_dl: Optional[float] = None
    notice: str = (
        "Synthetic CGM simulation active for demonstration only. "
        "Simulated readings never represent real device measurements or confirmed diagnoses."
    )


class SimulationReadingsResponse(BaseModel):
    """Unified simulated readings returned by GET /api/simulation/readings."""

    patient_id: str
    dataset_id: str
    is_synthetic: Literal[True] = True
    count: int
    readings: list[UnifiedCGMRecord]
