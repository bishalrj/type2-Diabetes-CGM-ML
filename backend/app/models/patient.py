"""Patient ORM model."""

from datetime import datetime
from typing import TYPE_CHECKING, Any, Optional

from sqlalchemy import Boolean, DateTime, Index, Integer, JSON, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

if TYPE_CHECKING:
    from app.models.cgm_reading import CGMReading
    from app.models.clinical_measurement import ClinicalMeasurement
    from app.models.prediction_history import PredictionHistory


class Patient(Base):
    """Represents a patient or research cohort participant."""

    __tablename__ = "patients"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    external_patient_id: Mapped[str] = mapped_column(
        String(128), unique=True, nullable=False, index=True
    )
    source_dataset: Mapped[Optional[str]] = mapped_column(String(100), nullable=True, index=True)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    age: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    sex: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    confirmed_diagnosis: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, index=True
    )
    original_label_definition: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    label_confirmed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    metadata_json: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    cgm_readings: Mapped[list["CGMReading"]] = relationship(
        back_populates="patient",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    clinical_measurements: Mapped[list["ClinicalMeasurement"]] = relationship(
        back_populates="patient",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    predictions: Mapped[list["PredictionHistory"]] = relationship(
        back_populates="patient",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    __table_args__ = (
        Index("ix_patients_dataset_confirmed", "source_dataset", "label_confirmed"),
    )
