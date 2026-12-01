"""CGMReading ORM model."""

from datetime import datetime
from typing import TYPE_CHECKING, Any, Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

if TYPE_CHECKING:
    from app.models.patient import Patient


class CGMReading(Base):
    """Represents a single Continuous Glucose Monitoring measurement."""

    __tablename__ = "cgm_readings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    patient_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("patients.id", ondelete="CASCADE"), nullable=False, index=True
    )
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    glucose_mg_dl: Mapped[float] = mapped_column(Float, nullable=False)
    raw_glucose_value: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    raw_unit: Mapped[str] = mapped_column(String(16), default="mg/dL", nullable=False)
    source_device: Mapped[str] = mapped_column(String(128), default="unknown", nullable=False)
    data_source: Mapped[str] = mapped_column(
        String(64), default="csv", nullable=False, index=True
    )
    dataset_id: Mapped[Optional[str]] = mapped_column(
        String(128), nullable=True, index=True
    )
    source_provenance: Mapped[Optional[dict[str, Any]]] = mapped_column(
        JSON, nullable=True
    )
    trend_direction: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    trend_arrow: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    is_simulated: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False, index=True
    )
    is_valid: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    quality_flags: Mapped[Optional[list[str] | dict[str, Any]]] = mapped_column(
        JSON, nullable=True
    )
    ingestion_batch_id: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, index=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    patient: Mapped["Patient"] = relationship(back_populates="cgm_readings")

    __table_args__ = (
        Index("ix_cgm_patient_recorded_at", "patient_id", "recorded_at"),
        Index("ix_cgm_source_recorded_at", "data_source", "recorded_at"),
        UniqueConstraint(
            "patient_id",
            "recorded_at",
            "source_device",
            name="uq_cgm_patient_time_device",
        ),
    )
