"""Physiological CGM simulation engine with circadian, meal, overnight, noise, and dropout modeling."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import numpy as np

from app.schemas.sources import VariabilityPattern


VARIABILITY_PROFILES: dict[VariabilityPattern, dict[str, float]] = {
    "normoglycemic": {
        "baseline": 94.0,
        "meal_amp": 30.0,
        "noise_sd": 3.5,
        "physio_sd": 3.0,
        "dawn": 6.0,
        "overnight_nadir": -5.0,
    },
    "prediabetic": {
        "baseline": 114.0,
        "meal_amp": 56.0,
        "noise_sd": 5.5,
        "physio_sd": 5.0,
        "dawn": 12.0,
        "overnight_nadir": -4.0,
    },
    "t2dm_early": {
        "baseline": 146.0,
        "meal_amp": 84.0,
        "noise_sd": 8.0,
        "physio_sd": 7.5,
        "dawn": 18.0,
        "overnight_nadir": 2.0,
    },
    "high_variability": {
        "baseline": 142.0,
        "meal_amp": 105.0,
        "noise_sd": 11.0,
        "physio_sd": 12.0,
        "dawn": 24.0,
        "overnight_nadir": -14.0,
    },
}


class PhysiologicalCGMSimulator:
    """
    Stateful physiological CGM engine simulating:
    - Daily circadian glucose patterns
    - Meal-related glycemic excursions (breakfast, lunch, dinner)
    - Overnight patterns (sleep nadir + dawn phenomenon)
    - Autocorrelated AR(1) random physiological variation
    - Sensor noise
    - Stochastic missing readings (sensor dropouts)
    - Distinct glycemic variability profiles
    """

    def __init__(
        self,
        patient_id: str,
        variability_pattern: VariabilityPattern = "prediabetic",
        interval_minutes: int = 5,
        missing_rate: float = 0.03,
        noise_sd: Optional[float] = None,
        source_device: Optional[str] = None,
        dataset_id: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.patient_id = patient_id
        self.variability_pattern = variability_pattern
        self.interval_minutes = interval_minutes
        self.missing_rate = missing_rate
        self.params = VARIABILITY_PROFILES[variability_pattern]
        self.noise_sd = noise_sd if noise_sd is not None else self.params["noise_sd"]
        self.source_device = source_device or f"Simulated-{variability_pattern}"
        self.dataset_id = dataset_id or f"synthetic_{variability_pattern}"
        self.rng = np.random.default_rng(seed)

        # Stateful physiological AR(1) drift & previous glucose for trend arrows
        self._ar_state = 0.0
        self._prev_glucose = self.params["baseline"]
        self._meal_hours = (
            7.5 + float(self.rng.uniform(-0.4, 0.4)),
            12.8 + float(self.rng.uniform(-0.5, 0.5)),
            19.3 + float(self.rng.uniform(-0.6, 0.6)),
        )

    def _compute_glucose_at(self, ts: datetime) -> float:
        hour_of_day = ts.hour + ts.minute / 60.0

        # Overnight sleep nadir (~02:30 UTC) + dawn phenomenon (~05:30 UTC)
        sleep_nadir = self.params["overnight_nadir"] * np.exp(
            -0.5 * ((hour_of_day - 2.5) / 1.6) ** 2
        )
        dawn_effect = self.params["dawn"] * np.exp(
            -0.5 * ((hour_of_day - 5.5) / 1.8) ** 2
        )

        # Mild daytime circadian baseline shift
        circadian_wave = 5.0 * np.sin((hour_of_day - 8.0) / 24.0 * 2.0 * np.pi)

        # Postprandial meal excursions
        meal_effect = 0.0
        for mh in self._meal_hours:
            delta_h = (hour_of_day - mh) % 24.0
            if 0.0 <= delta_h <= 4.5:
                peak_time = 1.05 if self.variability_pattern == "normoglycemic" else 1.4
                width = 0.75 if self.variability_pattern == "normoglycemic" else 1.05
                meal_effect += self.params["meal_amp"] * np.exp(
                    -0.5 * ((delta_h - peak_time) / width) ** 2
                )

        # Autocorrelated AR(1) physiological variation
        self._ar_state = 0.85 * self._ar_state + float(
            self.rng.normal(0.0, self.params["physio_sd"] * 0.45)
        )
        sensor_noise = float(self.rng.normal(0.0, self.noise_sd))

        raw_val = (
            self.params["baseline"]
            + circadian_wave
            + sleep_nadir
            + dawn_effect
            + meal_effect
            + self._ar_state
            + sensor_noise
        )
        return float(np.clip(raw_val, 42.0, 420.0))

    @staticmethod
    def _trend_from_delta(delta: float) -> tuple[str, str]:
        if delta > 7.5:
            return "SingleUp", "↑"
        if delta > 2.5:
            return "FortyFiveUp", "↗"
        if delta < -7.5:
            return "SingleDown", "↓"
        if delta < -2.5:
            return "FortyFiveDown", "↘"
        return "Flat", "→"

    def step_reading(self, ts: datetime, allow_missing: bool = True) -> Optional[dict[str, Any]]:
        """
        Generate one simulated reading at timestamp `ts`, returning None when a
        stochastic sensor dropout occurs.
        """
        if allow_missing and self.missing_rate > 0 and float(self.rng.random()) < self.missing_rate:
            return None

        glucose = self._compute_glucose_at(ts)
        delta = glucose - self._prev_glucose
        self._prev_glucose = glucose
        direction, arrow = self._trend_from_delta(delta)

        return {
            "patient_id": self.patient_id,
            "recorded_at": ts,
            "glucose_mg_dl": round(glucose, 2),
            "raw_glucose_value": round(glucose, 2),
            "raw_unit": "mg/dL",
            "source_device": self.source_device,
            "data_source": "simulated",
            "dataset_id": self.dataset_id,
            "source_provenance": {
                "source_type": "synthetic_simulation",
                "dataset_id": self.dataset_id,
                "variability_pattern": self.variability_pattern,
                "interval_minutes": self.interval_minutes,
                "missing_rate": self.missing_rate,
                "is_synthetic": True,
            },
            "trend_direction": direction,
            "trend_arrow": arrow,
            "is_simulated": True,
        }


def generate_simulated_cgm_records(
    patient_id: str,
    count: int = 288,
    start_time: Optional[datetime] = None,
    interval_minutes: int = 5,
    profile: VariabilityPattern = "prediabetic",
    source_device: Optional[str] = None,
    missing_rate: float = 0.0,
    noise_sd: Optional[float] = None,
    dataset_id: Optional[str] = None,
    seed: Optional[int] = None,
) -> list[dict[str, Any]]:
    """
    Generate physiologically realistic CGM readings for demonstration only.
    Simulated readings are always marked is_simulated=True and must never be used
    as confirmed diabetes diagnoses.
    """
    if count <= 0:
        return []

    end_dt = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    if start_time is None:
        current_dt = end_dt - timedelta(minutes=interval_minutes * (count - 1))
    else:
        current_dt = (
            start_time.replace(tzinfo=timezone.utc)
            if start_time.tzinfo is None
            else start_time.astimezone(timezone.utc)
        )

    sim = PhysiologicalCGMSimulator(
        patient_id=patient_id,
        variability_pattern=profile,
        interval_minutes=interval_minutes,
        missing_rate=missing_rate,
        noise_sd=noise_sd,
        source_device=source_device,
        dataset_id=dataset_id,
        seed=seed,
    )

    records: list[dict[str, Any]] = []
    for idx in range(count):
        ts = current_dt + timedelta(minutes=idx * interval_minutes)
        rec = sim.step_reading(ts, allow_missing=missing_rate > 0)
        if rec is not None:
            records.append(rec)

    return records
