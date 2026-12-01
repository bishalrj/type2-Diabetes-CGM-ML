"""ClinicalMeasurement ORM model."""

from datetime import datetime
from typing import TYPE_CHECKING, Any, Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, JSON, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

if TYPE_CHECKING:
    from app.models.patient import Patient


class ClinicalMeasurement(Base):
    """Stores confirmed clinical lab measurements and diagnostic labels without fabrication."""

    __tablename__ = "clinical_measurements"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    patient_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("patients.id", ondelete="CASCADE"), nullable=False, index=True
    )
    measured_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )
    dataset_name: Mapped[Optional[str]] = mapped_column(String(100), nullable=True, index=True)

    # Core clinical labs (nullable — missing clinical measurements are never fabricated)
    bmi: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    hba1c_percent: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    fasting_glucose_mg_dl: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    postprandial_2h_glucose_mg_dl: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    fasting_insulin_uiu_ml: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    homa_ir: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    systolic_bp: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    diastolic_bp: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    total_cholesterol_mg_dl: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    triglycerides_mg_dl: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    hdl_mg_dl: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    ldl_mg_dl: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    diabetes_duration_years: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Preserved clinical diagnosis labels and original definitions
    confirmed_label: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    original_label_value: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    original_label_definition: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_confirmed_diagnosis: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False, index=True
    )

    extra_measurements: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    patient: Mapped["Patient"] = relationship(back_populates="clinical_measurements")

    __table_args__ = (
        Index("ix_clinical_patient_measured_at", "patient_id", "measured_at"),
    )
