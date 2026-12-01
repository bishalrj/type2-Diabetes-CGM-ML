"""PredictionHistory ORM model."""

from datetime import datetime
from typing import TYPE_CHECKING, Any, Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, JSON, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

if TYPE_CHECKING:
    from app.models.model_metadata import ModelMetadata
    from app.models.patient import Patient


class PredictionHistory(Base):
    """Stores early Type-2 Diabetes prediction outcomes and explainability snapshots."""

    __tablename__ = "prediction_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    patient_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("patients.id", ondelete="CASCADE"), nullable=False, index=True
    )
    model_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("model_metadata.id", ondelete="SET NULL"), nullable=True, index=True
    )
    predicted_class: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    risk_probability: Mapped[float] = mapped_column(Float, nullable=False)
    risk_tier: Mapped[str] = mapped_column(String(32), nullable=False)
    window_start: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    window_end: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    feature_snapshot: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    explanation_summary: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    is_simulated_input: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    predicted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    patient: Mapped["Patient"] = relationship(back_populates="predictions")
    model: Mapped[Optional["ModelMetadata"]] = relationship(back_populates="predictions")

    __table_args__ = (
        Index("ix_prediction_patient_time", "patient_id", "predicted_at"),
    )
