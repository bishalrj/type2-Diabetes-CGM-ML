"""Synthetic CGM simulation adapter producing UnifiedCGMRecord streams."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from app.schemas.sources import UnifiedCGMRecord, VariabilityPattern
from app.services.adapters.base import AdapterResult, CGMSourceAdapter
from app.services.cgm_simulator import generate_simulated_cgm_records


class SyntheticCGMAdapter(CGMSourceAdapter):
    """Wraps the physiological CGM simulator and strictly tags every reading is_synthetic=True."""

    source_type = "synthetic_simulation"

    def generate(
        self,
        patient_id: str,
        count: int = 288,
        interval_minutes: int = 5,
        variability_pattern: VariabilityPattern = "prediabetic",
        missing_rate: float = 0.03,
        noise_sd: Optional[float] = None,
        start_time: Optional[datetime] = None,
        dataset_id: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> AdapterResult:
        """Generate synthetic CGM readings normalized into UnifiedCGMRecord."""
        resolved_dataset_id = dataset_id or f"synthetic_{variability_pattern}"
        raw = generate_simulated_cgm_records(
            patient_id=patient_id,
            count=count,
            start_time=start_time,
            interval_minutes=interval_minutes,
            profile=variability_pattern,
            missing_rate=missing_rate,
            noise_sd=noise_sd,
            dataset_id=resolved_dataset_id,
            seed=seed,
        )

        records = [
            UnifiedCGMRecord(
                patient_id=r["patient_id"],
                timestamp=r["recorded_at"],
                glucose_value=r["glucose_mg_dl"],
                glucose_unit="mg/dL",
                source_type="synthetic_simulation",
                dataset_id=resolved_dataset_id,
                is_synthetic=True,
                original_timestamp=r["recorded_at"].isoformat(),
                source_device=r["source_device"],
                trend_direction=r.get("trend_direction"),
                trend_arrow=r.get("trend_arrow"),
                provenance=r.get("source_provenance"),
            )
            for r in raw
        ]
        return AdapterResult(
            source_type="synthetic_simulation",
            dataset_id=resolved_dataset_id,
            is_synthetic=True,
            records=records,
            provenance={
                "source_type": "synthetic_simulation",
                "dataset_id": resolved_dataset_id,
                "variability_pattern": variability_pattern,
                "interval_minutes": interval_minutes,
                "missing_rate": missing_rate,
                "is_synthetic": True,
                "diagnosis_warning": "Synthetic readings must never be used as confirmed diabetes labels.",
            },
        )

    def to_unified_dict_list(self, result: AdapterResult) -> list[dict[str, Any]]:
        return [
            {
                "patient_id": r.patient_id,
                "recorded_at": r.timestamp,
                "glucose_mg_dl": r.glucose_value,
                "raw_glucose_value": r.glucose_value,
                "raw_unit": r.glucose_unit,
                "source_device": r.source_device or "Simulated-CGM",
                "data_source": "simulated",
                "dataset_id": r.dataset_id,
                "source_provenance": r.provenance,
                "trend_direction": r.trend_direction,
                "trend_arrow": r.trend_arrow,
                "is_simulated": True,
            }
            for r in result.records
        ]
