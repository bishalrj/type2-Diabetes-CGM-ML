"""Continuous background CGM simulation manager with adjustable playback speed."""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.models.cgm_reading import CGMReading
from app.models.patient import Patient
from app.schemas.sources import (
    SimulationConfigureRequest,
    SimulationReadingsResponse,
    SimulationStatusResponse,
    UnifiedCGMRecord,
    VariabilityPattern,
)
from app.services.cgm_service import CGMService
from app.services.cgm_simulator import PhysiologicalCGMSimulator
from app.utils.datetime_utils import ensure_utc

logger = logging.getLogger(__name__)


class SimulationManager:
    """Manages continuous synthetic CGM generation and DB persistence at configurable speed."""

    def __init__(self) -> None:
        self.is_running: bool = False
        self.patient_id: str = "sim_stream_01"
        self.dataset_id: str = "synthetic_sim_default"
        self.variability_pattern: VariabilityPattern = "prediabetic"
        self.interval_minutes: int = 5
        self.speed_multiplier: float = 300.0
        self.missing_rate: float = 0.03
        self.noise_sd: Optional[float] = None
        self.seed: Optional[int] = 42
        self.seed_history_count: int = 36

        self.readings_generated: int = 0
        self.readings_dropped_gap: int = 0
        self.started_at: Optional[datetime] = None
        self.last_reading_at: Optional[datetime] = None
        self.latest_glucose_mg_dl: Optional[float] = None

        self._sim_clock: Optional[datetime] = None
        self._simulator: Optional[PhysiologicalCGMSimulator] = None
        self._task: Optional[asyncio.Task[None]] = None

    @property
    def tick_interval_seconds(self) -> float:
        """Wall-clock seconds between emitted readings given interval_minutes & speed_multiplier."""
        raw = (self.interval_minutes * 60.0) / max(self.speed_multiplier, 1.0)
        return round(max(0.25, raw), 3)

    def _build_simulator(self) -> PhysiologicalCGMSimulator:
        return PhysiologicalCGMSimulator(
            patient_id=self.patient_id,
            variability_pattern=self.variability_pattern,
            interval_minutes=self.interval_minutes,
            missing_rate=self.missing_rate,
            noise_sd=self.noise_sd,
            dataset_id=self.dataset_id,
            seed=self.seed,
        )

    def configure(self, cfg: SimulationConfigureRequest) -> SimulationStatusResponse:
        """Update simulation configuration parameters."""
        self.patient_id = cfg.patient_id
        self.interval_minutes = cfg.interval_minutes
        self.variability_pattern = cfg.variability_pattern
        self.speed_multiplier = cfg.speed_multiplier
        self.missing_rate = cfg.missing_rate
        self.noise_sd = cfg.noise_sd
        self.seed_history_count = cfg.seed_history_count
        self.seed = cfg.seed
        self.dataset_id = f"synthetic_{cfg.variability_pattern}_{uuid.uuid4().hex[:6]}"
        self._simulator = self._build_simulator()
        return self.get_status()

    def _persist_single_record(self, db: Session, rec: dict) -> None:
        CGMService.persist_preprocessed_readings(
            db=db,
            clean_records=[rec],
            batch_id=self.dataset_id,
            source_dataset="synthetic_simulation",
        )

    async def start(
        self,
        db: Session,
        cfg: Optional[SimulationConfigureRequest] = None,
    ) -> SimulationStatusResponse:
        """Start synthetic CGM simulation (optionally configuring and seeding initial readings)."""
        if self.is_running:
            await self.stop()

        if cfg is not None:
            self.configure(cfg)
        elif self._simulator is None:
            self.dataset_id = f"synthetic_{self.variability_pattern}_{uuid.uuid4().hex[:6]}"
            self._simulator = self._build_simulator()

        assert self._simulator is not None
        self.readings_generated = 0
        self.readings_dropped_gap = 0
        self.started_at = datetime.now(timezone.utc)

        now_aligned = self.started_at.replace(second=0, microsecond=0)
        seed_count = self.seed_history_count
        if seed_count > 0:
            start_dt = now_aligned - timedelta(minutes=self.interval_minutes * (seed_count - 1))
            batch: list[dict] = []
            for idx in range(seed_count):
                ts = start_dt + timedelta(minutes=idx * self.interval_minutes)
                rec = self._simulator.step_reading(ts, allow_missing=self.missing_rate > 0)
                if rec is None:
                    self.readings_dropped_gap += 1
                else:
                    batch.append(rec)
                    self.last_reading_at = ts
                    self.latest_glucose_mg_dl = rec["glucose_mg_dl"]
            if batch:
                CGMService.persist_preprocessed_readings(
                    db=db,
                    clean_records=batch,
                    batch_id=self.dataset_id,
                    source_dataset="synthetic_simulation",
                )
                self.readings_generated += len(batch)
            self._sim_clock = now_aligned + timedelta(minutes=self.interval_minutes)
        else:
            self._sim_clock = now_aligned

        self.is_running = True
        self._task = asyncio.create_task(self._run_loop())
        logger.info(
            "Started synthetic CGM simulation for patient=%s pattern=%s speed=%.1fx (tick=%.2fs)",
            self.patient_id,
            self.variability_pattern,
            self.speed_multiplier,
            self.tick_interval_seconds,
        )
        return self.get_status()

    async def _run_loop(self) -> None:
        try:
            while self.is_running:
                await asyncio.sleep(self.tick_interval_seconds)
                if not self.is_running or self._simulator is None or self._sim_clock is None:
                    break

                ts = self._sim_clock
                self._sim_clock = self._sim_clock + timedelta(minutes=self.interval_minutes)
                rec = self._simulator.step_reading(ts, allow_missing=self.missing_rate > 0)
                if rec is None:
                    self.readings_dropped_gap += 1
                    continue

                db = SessionLocal()
                try:
                    self._persist_single_record(db, rec)
                finally:
                    db.close()

                self.readings_generated += 1
                self.last_reading_at = ts
                self.latest_glucose_mg_dl = rec["glucose_mg_dl"]
        except asyncio.CancelledError:
            logger.info("Synthetic CGM simulation loop cancelled cleanly.")
        except Exception as exc:
            logger.exception("Synthetic CGM simulation loop error: %s", exc)
            self.is_running = False

    async def stop(self) -> SimulationStatusResponse:
        """Stop the active synthetic CGM simulation loop."""
        self.is_running = False
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None
        return self.get_status()

    def get_status(self) -> SimulationStatusResponse:
        """Return current simulation state and metadata."""
        return SimulationStatusResponse(
            is_running=self.is_running,
            patient_id=self.patient_id,
            dataset_id=self.dataset_id,
            variability_pattern=self.variability_pattern,
            interval_minutes=self.interval_minutes,
            speed_multiplier=self.speed_multiplier,
            tick_interval_seconds=self.tick_interval_seconds,
            missing_rate=self.missing_rate,
            noise_sd=self.noise_sd,
            readings_generated=self.readings_generated,
            readings_dropped_simulated_gap=self.readings_dropped_gap,
            started_at=self.started_at,
            last_reading_at=self.last_reading_at,
            latest_glucose_mg_dl=self.latest_glucose_mg_dl,
        )

    def get_readings(
        self,
        db: Session,
        patient_id: Optional[str] = None,
        limit: int = 200,
    ) -> SimulationReadingsResponse:
        """Return persisted synthetic simulation readings in UnifiedCGMRecord format."""
        target_pid = patient_id or self.patient_id
        rows = (
            db.query(CGMReading, Patient.external_patient_id)
            .join(Patient, CGMReading.patient_id == Patient.id)
            .filter(
                Patient.external_patient_id == target_pid,
                CGMReading.is_simulated.is_(True),
            )
            .order_by(CGMReading.recorded_at.desc())
            .limit(limit)
            .all()
        )
        unified = [
            UnifiedCGMRecord(
                patient_id=ext_pid,
                timestamp=ensure_utc(r.recorded_at),
                glucose_value=r.glucose_mg_dl,
                glucose_unit="mg/dL",
                source_type="synthetic_simulation",
                dataset_id=r.dataset_id or self.dataset_id,
                is_synthetic=True,
                original_timestamp=ensure_utc(r.recorded_at).isoformat(),
                source_device=r.source_device,
                trend_direction=r.trend_direction,
                trend_arrow=r.trend_arrow,
                provenance=r.source_provenance,
            )
            for r, ext_pid in reversed(rows)
        ]
        return SimulationReadingsResponse(
            patient_id=target_pid,
            dataset_id=self.dataset_id,
            count=len(unified),
            readings=unified,
        )


simulation_manager = SimulationManager()
