"""CGM and clinical feature engineering for Type-2 Diabetes risk classification."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal, Optional, Sequence

import numpy as np

from app.config import get_settings
from app.utils.datetime_utils import ensure_utc


CGM_CORE_FEATURE_NAMES: list[str] = [
    # Statistical
    "mean_glucose",
    "median_glucose",
    "min_glucose",
    "max_glucose",
    "std_glucose",
    "cv_glucose",
    "p10_glucose",
    "p25_glucose",
    "p75_glucose",
    "p90_glucose",
    "iqr_glucose",
    # Temporal
    "morning_mean_glucose",
    "afternoon_evening_mean_glucose",
    "nighttime_mean_glucose",
    "overnight_glucose_std",
    "overnight_glucose_cv",
    "day_night_mean_diff",
    "hourly_pattern_std",
    "glucose_trend_slope_mg_dl_per_hr",
    "mean_abs_roc_mg_dl_per_min",
    "max_abs_roc_mg_dl_per_min",
    "glucose_excursions_per_day",
    "mage_approx",
    # Clinical CGM metrics
    "tir_70_180_pct",
    "tight_tir_70_140_pct",
    "tar_above_180_pct",
    "tar_level1_181_250_pct",
    "tar_level2_above_250_pct",
    "tbr_below_70_pct",
    "tbr_level1_54_69_pct",
    "tbr_level2_below_54_pct",
    "gmi_percent",
    "j_index",
    "lbgi",
    "hbgi",
    # Coverage & missingness indicators
    "coverage_pct",
    "missing_data_pct",
    "gap_count",
    "has_morning_data",
    "has_nighttime_data",
]

WINDOW_7D_FEATURE_NAMES: list[str] = [
    "w7d_available",
    "w7d_coverage_pct",
    "w7d_mean_glucose",
    "w7d_cv_glucose",
    "w7d_tir_70_180_pct",
    "w7d_tight_tir_70_140_pct",
    "w7d_tar_above_180_pct",
    "w7d_overnight_glucose_std",
    "w7d_glucose_excursions_per_day",
    "w7d_hbgi",
]

CLINICAL_FEATURE_NAMES: list[str] = [
    "age",
    "bmi",
    "hba1c_percent",
    "systolic_bp",
    "diastolic_bp",
    "family_history_diabetes",
    "hypertension_history",
    "gestational_diabetes_history",
    "fasting_glucose_mg_dl",
    "clinical_features_present_count",
]

ALL_MODEL_FEATURE_NAMES: list[str] = (
    CGM_CORE_FEATURE_NAMES + WINDOW_7D_FEATURE_NAMES + CLINICAL_FEATURE_NAMES
)


@dataclass
class WindowCoverageReport:
    """Data coverage and missingness diagnostics for an observation window."""

    window_label: str
    window_hours: int
    actual_readings: int
    expected_readings: int
    inferred_interval_minutes: int
    coverage_pct: float
    missing_data_pct: float
    span_hours: float
    gap_count: int
    meets_min_coverage: bool
    has_morning_data: bool
    has_nighttime_data: bool
    start_time: Optional[datetime]
    end_time: Optional[datetime]

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_label": self.window_label,
            "window_hours": self.window_hours,
            "actual_readings": self.actual_readings,
            "expected_readings": self.expected_readings,
            "inferred_interval_minutes": self.inferred_interval_minutes,
            "coverage_pct": self.coverage_pct,
            "missing_data_pct": self.missing_data_pct,
            "span_hours": self.span_hours,
            "gap_count": self.gap_count,
            "meets_min_coverage": self.meets_min_coverage,
            "has_morning_data": self.has_morning_data,
            "has_nighttime_data": self.has_nighttime_data,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
        }


@dataclass
class FeatureExtractionResult:
    """Extracted ML feature dictionary paired with coverage & quality diagnostics."""

    features: dict[str, Optional[float]]
    coverage_24h: WindowCoverageReport
    coverage_7d: WindowCoverageReport
    quality_tier: Literal["sufficient", "partial", "insufficient"]
    missing_clinical_fields: list[str]
    provided_clinical_fields: list[str]
    warnings: list[str]


class CGMFeatureExtractor:
    """
    Extracts statistical, temporal, and clinical CGM features across 24-hour and 7-day
    observation windows, integrating optional clinical measurements without fabrication.
    """

    def __init__(
        self,
        expected_interval_minutes: Optional[int] = None,
        gap_threshold_minutes: Optional[int] = None,
        min_coverage_pct_24h: Optional[float] = None,
        min_coverage_pct_7d: Optional[float] = None,
    ) -> None:
        settings = get_settings()
        self.expected_interval_minutes = (
            expected_interval_minutes
            if expected_interval_minutes is not None
            else settings.cgm_expected_interval_minutes
        )
        self.gap_threshold_minutes = (
            gap_threshold_minutes
            if gap_threshold_minutes is not None
            else settings.cgm_gap_threshold_minutes
        )
        self.min_coverage_pct_24h = (
            min_coverage_pct_24h
            if min_coverage_pct_24h is not None
            else settings.cgm_min_coverage_pct_24h
        )
        self.min_coverage_pct_7d = (
            min_coverage_pct_7d
            if min_coverage_pct_7d is not None
            else settings.cgm_min_coverage_pct_7d
        )

    @staticmethod
    def _normalize_series(readings: Sequence[dict[str, Any]]) -> list[tuple[datetime, float]]:
        """Extract chronologically sorted (UTC timestamp, glucose_mg_dl) pairs."""
        pairs: list[tuple[datetime, float]] = []
        for item in readings:
            ts = item.get("recorded_at")
            glu = item.get("glucose_mg_dl")
            if ts is None or glu is None:
                continue
            if isinstance(ts, str):
                ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            ts_utc = ensure_utc(ts)
            try:
                val = float(glu)
            except (TypeError, ValueError):
                continue
            if np.isfinite(val) and val > 0:
                pairs.append((ts_utc, val))
        pairs.sort(key=lambda x: x[0])
        return pairs

    def _infer_cadence_minutes(self, timestamps: list[datetime]) -> int:
        """Infer nominal CGM sensor cadence (e.g., 5-min Dexcom or 15-min Libre)."""
        if len(timestamps) < 3:
            return self.expected_interval_minutes
        deltas = [
            (timestamps[i] - timestamps[i - 1]).total_seconds() / 60.0
            for i in range(1, len(timestamps))
        ]
        positive_deltas = [d for d in deltas if 1.0 <= d <= 30.0]
        if not positive_deltas:
            return self.expected_interval_minutes
        median_delta = float(np.median(positive_deltas))
        # Snap to common CGM sensor cadences (5, 10, 15 min)
        if median_delta <= 7.5:
            return 5
        if median_delta <= 12.5:
            return 10
        return 15

    @staticmethod
    def _compute_lbgi_hbgi(glucose_arr: np.ndarray) -> tuple[float, float]:
        """Compute Kovatchev Low and High Blood Glucose Risk Indices (LBGI, HBGI)."""
        # Symmetrization transform f(BG) = 1.509 * ((ln(BG))^1.084 - 5.381)
        safe_bg = np.clip(glucose_arr, 20.0, 600.0)
        f_bg = 1.509 * ((np.log(safe_bg) ** 1.084) - 5.381)
        rl = np.where(f_bg < 0.0, 10.0 * (f_bg**2), 0.0)
        rh = np.where(f_bg > 0.0, 10.0 * (f_bg**2), 0.0)
        return float(np.mean(rl)), float(np.mean(rh))

    @staticmethod
    def _compute_excursions_and_mage(glucose_arr: np.ndarray) -> tuple[int, float]:
        """Count glycemic excursions exceeding 1 SD and approximate MAGE."""
        if len(glucose_arr) < 3:
            return 0, 0.0
        sd = float(np.std(glucose_arr, ddof=1))
        if sd <= 0.0:
            return 0, 0.0

        # Identify local turning points (extrema) with > 1 SD swing amplitude
        excursions: list[float] = []
        last_ext = float(glucose_arr[0])
        direction = 0  # 1 rising, -1 falling

        for val in glucose_arr[1:]:
            val_f = float(val)
            if direction == 0:
                if val_f - last_ext >= sd:
                    direction = 1
                    excursions.append(val_f - last_ext)
                    last_ext = val_f
                elif last_ext - val_f >= sd:
                    direction = -1
                    last_ext = val_f
            elif direction == 1:
                if val_f > last_ext:
                    excursions[-1] += val_f - last_ext
                    last_ext = val_f
                elif last_ext - val_f >= sd:
                    direction = -1
                    last_ext = val_f
            else:  # direction == -1
                if val_f < last_ext:
                    last_ext = val_f
                elif val_f - last_ext >= sd:
                    direction = 1
                    excursions.append(val_f - last_ext)
                    last_ext = val_f

        significant = [amp for amp in excursions if amp >= sd]
        mage = float(np.mean(significant)) if significant else 0.0
        return len(significant), mage

    def extract_window_features(
        self,
        pairs: list[tuple[datetime, float]],
        window_hours: int,
        window_label: str,
        min_coverage_pct: float,
        reference_end_time: Optional[datetime] = None,
    ) -> tuple[dict[str, Optional[float]], WindowCoverageReport]:
        """Extract all CGM statistical, temporal, and clinical features for one window."""
        if not pairs:
            empty_cov = WindowCoverageReport(
                window_label=window_label,
                window_hours=window_hours,
                actual_readings=0,
                expected_readings=int(window_hours * 60 / self.expected_interval_minutes),
                inferred_interval_minutes=self.expected_interval_minutes,
                coverage_pct=0.0,
                missing_data_pct=100.0,
                span_hours=0.0,
                gap_count=0,
                meets_min_coverage=False,
                has_morning_data=False,
                has_nighttime_data=False,
                start_time=None,
                end_time=None,
            )
            empty_feats: dict[str, Optional[float]] = {name: None for name in CGM_CORE_FEATURE_NAMES}
            empty_feats.update(
                {
                    "coverage_pct": 0.0,
                    "missing_data_pct": 100.0,
                    "gap_count": 0.0,
                    "has_morning_data": 0.0,
                    "has_nighttime_data": 0.0,
                }
            )
            return empty_feats, empty_cov

        end_dt = ensure_utc(reference_end_time) if reference_end_time else pairs[-1][0]
        start_dt = end_dt - timedelta(hours=window_hours)
        window_pairs = [(ts, val) for ts, val in pairs if start_dt < ts <= end_dt]

        if not window_pairs:
            return self.extract_window_features(
                pairs=[],
                window_hours=window_hours,
                window_label=window_label,
                min_coverage_pct=min_coverage_pct,
                reference_end_time=end_dt,
            )

        timestamps = [ts for ts, _ in window_pairs]
        values = np.asarray([val for _, val in window_pairs], dtype=float)
        cadence = self._infer_cadence_minutes(timestamps)
        expected_readings = max(1, int(round((window_hours * 60.0) / cadence)))
        actual_readings = len(values)
        coverage_pct = min(100.0, round(actual_readings / expected_readings * 100.0, 2))
        missing_data_pct = round(max(0.0, 100.0 - coverage_pct), 2)
        span_hours = round((timestamps[-1] - timestamps[0]).total_seconds() / 3600.0, 2)

        # Gaps and contiguous rate of change
        gap_count = 0
        roc_abs_values: list[float] = []
        gap_limit = max(float(self.gap_threshold_minutes), float(cadence) * 2.0)

        for i in range(1, len(timestamps)):
            delta_min = (timestamps[i] - timestamps[i - 1]).total_seconds() / 60.0
            if delta_min > gap_limit:
                gap_count += 1
            elif delta_min > 0:
                roc_abs_values.append(abs(float(values[i] - values[i - 1])) / delta_min)

        meets_coverage = coverage_pct >= min_coverage_pct and actual_readings >= 12

        # Statistical metrics
        mean_g = float(np.mean(values))
        median_g = float(np.median(values))
        min_g = float(np.min(values))
        max_g = float(np.max(values))
        std_g = float(np.std(values, ddof=1)) if actual_readings > 1 else 0.0
        cv_g = (std_g / mean_g * 100.0) if mean_g > 0 else 0.0
        p10, p25, p75, p90 = [float(x) for x in np.percentile(values, [10, 25, 75, 90])]
        iqr_g = p75 - p25

        # Temporal sub-windows (never fabricate if sub-window has no readings)
        morning_vals = [v for ts, v in window_pairs if 6 <= ts.hour < 12]
        afternoon_vals = [v for ts, v in window_pairs if 12 <= ts.hour < 24]
        night_vals = [v for ts, v in window_pairs if 0 <= ts.hour < 6]
        daytime_vals = [v for ts, v in window_pairs if 6 <= ts.hour < 22]

        has_morning = len(morning_vals) > 0
        has_night = len(night_vals) > 0

        morning_mean = round(float(np.mean(morning_vals)), 3) if morning_vals else None
        afternoon_mean = round(float(np.mean(afternoon_vals)), 3) if afternoon_vals else None
        night_mean = round(float(np.mean(night_vals)), 3) if night_vals else None

        if len(night_vals) > 1:
            night_arr = np.asarray(night_vals, dtype=float)
            overnight_std = round(float(np.std(night_arr, ddof=1)), 3)
            overnight_cv = (
                round(overnight_std / float(np.mean(night_arr)) * 100.0, 3)
                if float(np.mean(night_arr)) > 0
                else None
            )
        elif len(night_vals) == 1:
            overnight_std = 0.0
            overnight_cv = 0.0
        else:
            overnight_std = None
            overnight_cv = None

        day_night_diff = (
            round(float(np.mean(daytime_vals)) - float(np.mean(night_vals)), 3)
            if daytime_vals and night_vals
            else None
        )

        # Hourly diurnal pattern std across observed hours
        hourly_buckets: dict[int, list[float]] = {}
        for ts, v in window_pairs:
            hourly_buckets.setdefault(ts.hour, []).append(v)
        if len(hourly_buckets) > 1:
            hourly_means = [float(np.mean(vs)) for vs in hourly_buckets.values()]
            hourly_pattern_std = round(float(np.std(hourly_means, ddof=1)), 3)
        else:
            hourly_pattern_std = 0.0

        # Trend slope (mg/dL per hour)
        if actual_readings >= 2 and span_hours > 0:
            t_hours = np.asarray(
                [(ts - timestamps[0]).total_seconds() / 3600.0 for ts in timestamps],
                dtype=float,
            )
            slope = float(np.polyfit(t_hours, values, 1)[0])
        else:
            slope = 0.0

        mean_roc = round(float(np.mean(roc_abs_values)), 4) if roc_abs_values else None
        max_roc = round(float(np.max(roc_abs_values)), 4) if roc_abs_values else None

        excursions_count, mage_approx = self._compute_excursions_and_mage(values)
        effective_days = max(span_hours / 24.0, 1.0 / 24.0)
        excursions_per_day = round(excursions_count / effective_days, 3)

        # Clinical glycemic ranges
        tir_70_180 = float(np.mean((values >= 70.0) & (values <= 180.0)) * 100.0)
        tight_tir = float(np.mean((values >= 70.0) & (values <= 140.0)) * 100.0)
        tar_above_180 = float(np.mean(values > 180.0) * 100.0)
        tar_l1 = float(np.mean((values > 180.0) & (values <= 250.0)) * 100.0)
        tar_l2 = float(np.mean(values > 250.0) * 100.0)
        tbr_below_70 = float(np.mean(values < 70.0) * 100.0)
        tbr_l1 = float(np.mean((values >= 54.0) & (values < 70.0)) * 100.0)
        tbr_l2 = float(np.mean(values < 54.0) * 100.0)

        gmi = 3.31 + (0.02392 * mean_g)
        j_index = 0.001 * ((mean_g + std_g) ** 2)
        lbgi, hbgi = self._compute_lbgi_hbgi(values)

        features: dict[str, Optional[float]] = {
            "mean_glucose": round(mean_g, 3),
            "median_glucose": round(median_g, 3),
            "min_glucose": round(min_g, 3),
            "max_glucose": round(max_g, 3),
            "std_glucose": round(std_g, 3),
            "cv_glucose": round(cv_g, 3),
            "p10_glucose": round(p10, 3),
            "p25_glucose": round(p25, 3),
            "p75_glucose": round(p75, 3),
            "p90_glucose": round(p90, 3),
            "iqr_glucose": round(iqr_g, 3),
            "morning_mean_glucose": morning_mean,
            "afternoon_evening_mean_glucose": afternoon_mean,
            "nighttime_mean_glucose": night_mean,
            "overnight_glucose_std": overnight_std,
            "overnight_glucose_cv": overnight_cv,
            "day_night_mean_diff": day_night_diff,
            "hourly_pattern_std": hourly_pattern_std,
            "glucose_trend_slope_mg_dl_per_hr": round(slope, 4),
            "mean_abs_roc_mg_dl_per_min": mean_roc,
            "max_abs_roc_mg_dl_per_min": max_roc,
            "glucose_excursions_per_day": excursions_per_day,
            "mage_approx": round(mage_approx, 3),
            "tir_70_180_pct": round(tir_70_180, 2),
            "tight_tir_70_140_pct": round(tight_tir, 2),
            "tar_above_180_pct": round(tar_above_180, 2),
            "tar_level1_181_250_pct": round(tar_l1, 2),
            "tar_level2_above_250_pct": round(tar_l2, 2),
            "tbr_below_70_pct": round(tbr_below_70, 2),
            "tbr_level1_54_69_pct": round(tbr_l1, 2),
            "tbr_level2_below_54_pct": round(tbr_l2, 2),
            "gmi_percent": round(gmi, 3),
            "j_index": round(j_index, 3),
            "lbgi": round(lbgi, 3),
            "hbgi": round(hbgi, 3),
            "coverage_pct": coverage_pct,
            "missing_data_pct": missing_data_pct,
            "gap_count": float(gap_count),
            "has_morning_data": 1.0 if has_morning else 0.0,
            "has_nighttime_data": 1.0 if has_night else 0.0,
        }

        coverage = WindowCoverageReport(
            window_label=window_label,
            window_hours=window_hours,
            actual_readings=actual_readings,
            expected_readings=expected_readings,
            inferred_interval_minutes=cadence,
            coverage_pct=coverage_pct,
            missing_data_pct=missing_data_pct,
            span_hours=span_hours,
            gap_count=gap_count,
            meets_min_coverage=meets_coverage,
            has_morning_data=has_morning,
            has_nighttime_data=has_night,
            start_time=timestamps[0],
            end_time=timestamps[-1],
        )
        return features, coverage

    @staticmethod
    def extract_clinical_features(
        clinical_inputs: Optional[dict[str, Any]] = None,
    ) -> tuple[dict[str, Optional[float]], list[str], list[str]]:
        """
        Normalize optional clinical inputs without inventing missing values.
        Missing clinical measurements remain None so downstream pipelines track and impute safely.
        """
        raw = clinical_inputs or {}

        def _opt_float(key: str) -> Optional[float]:
            val = raw.get(key)
            if val is None or val == "":
                return None
            try:
                f = float(val)
                return f if np.isfinite(f) else None
            except (TypeError, ValueError):
                return None

        def _opt_bool_float(key: str) -> Optional[float]:
            val = raw.get(key)
            if val is None or val == "":
                return None
            if isinstance(val, bool):
                return 1.0 if val else 0.0
            if isinstance(val, (int, float)) and np.isfinite(val):
                return 1.0 if float(val) != 0.0 else 0.0
            text = str(val).strip().lower()
            if text in {"1", "true", "yes", "y"}:
                return 1.0
            if text in {"0", "false", "no", "n"}:
                return 0.0
            return None

        extracted: dict[str, Optional[float]] = {
            "age": _opt_float("age"),
            "bmi": _opt_float("bmi"),
            "hba1c_percent": _opt_float("hba1c_percent"),
            "systolic_bp": _opt_float("systolic_bp"),
            "diastolic_bp": _opt_float("diastolic_bp"),
            "family_history_diabetes": _opt_bool_float("family_history_diabetes"),
            "hypertension_history": _opt_bool_float("hypertension_history"),
            "gestational_diabetes_history": _opt_bool_float("gestational_diabetes_history"),
            "fasting_glucose_mg_dl": _opt_float("fasting_glucose_mg_dl"),
        }

        provided = [k for k, v in extracted.items() if v is not None]
        missing = [k for k, v in extracted.items() if v is None]
        extracted["clinical_features_present_count"] = float(len(provided))
        return extracted, provided, missing

    def extract_patient_features(
        self,
        readings: Sequence[dict[str, Any]],
        clinical_inputs: Optional[dict[str, Any]] = None,
        reference_end_time: Optional[datetime] = None,
    ) -> FeatureExtractionResult:
        """
        Build a complete feature dictionary combining 24-hour primary CGM features,
        7-day CGM observation window summaries (when sufficient data exists),
        and optional clinical features.
        """
        pairs = self._normalize_series(readings)
        warnings: list[str] = []

        core_24h, cov_24h = self.extract_window_features(
            pairs=pairs,
            window_hours=24,
            window_label="24h",
            min_coverage_pct=self.min_coverage_pct_24h,
            reference_end_time=reference_end_time,
        )

        feats_7d_raw, cov_7d = self.extract_window_features(
            pairs=pairs,
            window_hours=168,
            window_label="7d",
            min_coverage_pct=self.min_coverage_pct_7d,
            reference_end_time=reference_end_time,
        )

        # Require >= 48h span & >= min_coverage_pct_7d to populate 7-day longitudinal features
        w7d_sufficient = cov_7d.meets_min_coverage and cov_7d.span_hours >= 48.0
        if w7d_sufficient:
            w7d_features: dict[str, Optional[float]] = {
                "w7d_available": 1.0,
                "w7d_coverage_pct": cov_7d.coverage_pct,
                "w7d_mean_glucose": feats_7d_raw["mean_glucose"],
                "w7d_cv_glucose": feats_7d_raw["cv_glucose"],
                "w7d_tir_70_180_pct": feats_7d_raw["tir_70_180_pct"],
                "w7d_tight_tir_70_140_pct": feats_7d_raw["tight_tir_70_140_pct"],
                "w7d_tar_above_180_pct": feats_7d_raw["tar_above_180_pct"],
                "w7d_overnight_glucose_std": feats_7d_raw["overnight_glucose_std"],
                "w7d_glucose_excursions_per_day": feats_7d_raw["glucose_excursions_per_day"],
                "w7d_hbgi": feats_7d_raw["hbgi"],
            }
        else:
            w7d_features = {name: None for name in WINDOW_7D_FEATURE_NAMES}
            w7d_features["w7d_available"] = 0.0
            w7d_features["w7d_coverage_pct"] = cov_7d.coverage_pct
            if pairs:
                warnings.append(
                    f"7-day window lacks minimum coverage ({cov_7d.coverage_pct:.1f}% over "
                    f"{cov_7d.span_hours:.1f}h); 7-day features left unset rather than fabricated."
                )

        clinical_feats, provided_clin, missing_clin = self.extract_clinical_features(clinical_inputs)

        if not cov_24h.meets_min_coverage:
            warnings.append(
                f"24-hour window coverage is {cov_24h.coverage_pct:.1f}% "
                f"({cov_24h.actual_readings}/{cov_24h.expected_readings} readings), below recommended "
                f"{self.min_coverage_pct_24h:.0f}% threshold."
            )
        if not cov_24h.has_nighttime_data:
            warnings.append("No overnight (00:00-06:00) CGM readings in 24h window.")
        if not cov_24h.has_morning_data:
            warnings.append("No morning (06:00-12:00) CGM readings in 24h window.")
        if missing_clin:
            warnings.append(
                f"Optional clinical fields not provided (not fabricated): {', '.join(missing_clin)}."
            )

        if cov_24h.actual_readings < 6:
            quality_tier: Literal["sufficient", "partial", "insufficient"] = "insufficient"
        elif cov_24h.meets_min_coverage:
            quality_tier = "sufficient"
        else:
            quality_tier = "partial"

        combined: dict[str, Optional[float]] = {}
        combined.update(core_24h)
        combined.update(w7d_features)
        combined.update(clinical_feats)

        return FeatureExtractionResult(
            features=combined,
            coverage_24h=cov_24h,
            coverage_7d=cov_7d,
            quality_tier=quality_tier,
            missing_clinical_fields=missing_clin,
            provided_clinical_fields=provided_clin,
            warnings=warnings,
        )

    def extract_non_overlapping_windows(
        self,
        readings: Sequence[dict[str, Any]],
        clinical_inputs: Optional[dict[str, Any]] = None,
        window_hours: int = 24,
        min_readings_per_window: int = 12,
    ) -> list[FeatureExtractionResult]:
        """
        Slice a patient's chronological CGM stream into non-overlapping observation windows
        to prevent temporal data leakage across windows.
        """
        pairs = self._normalize_series(readings)
        if not pairs:
            return []

        results: list[FeatureExtractionResult] = []
        cursor_start = pairs[0][0]
        last_ts = pairs[-1][0]
        step = timedelta(hours=window_hours)

        while cursor_start <= last_ts:
            window_end = cursor_start + step
            slice_pairs = [(ts, val) for ts, val in pairs if cursor_start <= ts < window_end]
            if len(slice_pairs) >= min_readings_per_window:
                # Pass full history up to window_end so 7d context never peeks into future windows!
                history_up_to_end = [(ts, val) for ts, val in pairs if ts < window_end]
                feat_res = self.extract_patient_features(
                    readings=[
                        {"recorded_at": ts, "glucose_mg_dl": val} for ts, val in history_up_to_end
                    ],
                    clinical_inputs=clinical_inputs,
                    reference_end_time=slice_pairs[-1][0],
                )
                results.append(feat_res)
            cursor_start = window_end

        return results
