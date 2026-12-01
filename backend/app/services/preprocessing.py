"""CGM data preprocessing, validation, gap detection, and glycemic metric computation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from app.config import get_settings
from app.schemas.cgm import (
    CGMGapInterval,
    CGMPreprocessingReport,
    GlycemicMetricsSummary,
    PatientPreprocessingStats,
)
from app.utils.datetime_utils import parse_timestamp_utc
from app.utils.glucose_units import convert_to_mg_dl, normalize_unit_name

logger = logging.getLogger(__name__)


@dataclass
class PreprocessedCGMResult:
    """Container holding clean patient-separated CGM records and the audit report."""

    clean_records: list[dict[str, Any]]
    report: CGMPreprocessingReport


class CGMPreprocessor:
    """
    Cleans, validates, chronologically sorts, and audits CGM time-series data
    strictly separated by patient without fabricating missing clinical values.
    """

    TIMESTAMP_ALIASES = ("recorded_at", "timestamp", "dateString", "datetime", "time", "date")
    GLUCOSE_ALIASES = ("glucose_mg_dl", "glucose", "sgv", "glucose_value", "bg", "cgm")
    PATIENT_ALIASES = ("patient_id", "external_patient_id", "subject_id", "participant_id")
    DEVICE_ALIASES = ("source_device", "device", "sensor", "source")
    UNIT_ALIASES = ("raw_unit", "unit", "units")

    def __init__(
        self,
        min_valid_mg_dl: Optional[float] = None,
        max_valid_mg_dl: Optional[float] = None,
        expected_interval_minutes: Optional[int] = None,
        gap_threshold_minutes: Optional[int] = None,
    ) -> None:
        settings = get_settings()
        self.min_valid_mg_dl = (
            min_valid_mg_dl if min_valid_mg_dl is not None else settings.cgm_min_valid_mg_dl
        )
        self.max_valid_mg_dl = (
            max_valid_mg_dl if max_valid_mg_dl is not None else settings.cgm_max_valid_mg_dl
        )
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

    @staticmethod
    def _find_column(columns: Iterable[str], aliases: tuple[str, ...]) -> Optional[str]:
        col_map = {c.strip().lower(): c for c in columns}
        for alias in aliases:
            if alias.lower() in col_map:
                return col_map[alias.lower()]
        return None

    def preprocess_records(
        self,
        records: list[dict[str, Any]] | pd.DataFrame,
        default_patient_id: Optional[str] = None,
        default_source_device: str = "unknown",
        default_data_source: str = "csv",
        default_unit: str = "mg/dL",
        is_simulated: bool = False,
    ) -> PreprocessedCGMResult:
        """
        Validate, normalize, deduplicate, sort, and detect missing intervals per patient.
        """
        df = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
        warnings: list[str] = []

        if df.empty:
            report = CGMPreprocessingReport(
                total_raw_records=0,
                total_valid_records=0,
                total_missing_values_dropped=0,
                total_invalid_timestamps_dropped=0,
                total_invalid_glucose_dropped=0,
                total_duplicates_removed=0,
                total_irregular_intervals_flagged=0,
                total_missing_intervals_detected=0,
                patients_processed=[],
                per_patient_stats=[],
                warnings=["Input dataset contained zero CGM rows."],
            )
            return PreprocessedCGMResult(clean_records=[], report=report)

        # Strip whitespace around column names
        df.columns = [str(c).strip() for c in df.columns]

        ts_col = self._find_column(df.columns, self.TIMESTAMP_ALIASES)
        glu_col = self._find_column(df.columns, self.GLUCOSE_ALIASES)
        pid_col = self._find_column(df.columns, self.PATIENT_ALIASES)
        dev_col = self._find_column(df.columns, self.DEVICE_ALIASES)
        unit_col = self._find_column(df.columns, self.UNIT_ALIASES)

        if ts_col is None:
            raise ValueError(
                f"Missing required timestamp column. Expected one of: {self.TIMESTAMP_ALIASES}"
            )
        if glu_col is None:
            raise ValueError(
                f"Missing required glucose column. Expected one of: {self.GLUCOSE_ALIASES}"
            )
        if pid_col is None and not default_patient_id:
            raise ValueError(
                "Missing patient identifier column and no default patient_id was provided."
            )

        # Normalize working dataframe columns without mutating caller state
        work = pd.DataFrame()
        work["raw_patient_id"] = (
            df[pid_col] if pid_col is not None else pd.Series([default_patient_id] * len(df))
        )
        work["raw_timestamp"] = df[ts_col]
        work["raw_glucose"] = df[glu_col]
        work["source_device"] = (
            df[dev_col].fillna(default_source_device).astype(str).str.strip()
            if dev_col is not None
            else default_source_device
        )
        work.loc[work["source_device"] == "", "source_device"] = default_source_device

        work["raw_unit"] = (
            df[unit_col].fillna(default_unit).astype(str)
            if unit_col is not None
            else default_unit
        )

        # Preserve optional metadata columns if present
        for opt_col in (
            "trend_direction",
            "trend_arrow",
            "data_source",
            "is_simulated",
            "dataset_id",
            "source_provenance",
        ):
            if opt_col in df.columns:
                work[opt_col] = df[opt_col]

        # Fill missing patient_id with default_patient_id only when explicitly supplied
        if default_patient_id:
            work["raw_patient_id"] = work["raw_patient_id"].fillna(default_patient_id)

        work["patient_id"] = work["raw_patient_id"].apply(
            lambda v: None if pd.isna(v) or str(v).strip() == "" else str(v).strip()
        )

        # Separate patient-wise (keep unattributed rows accounted for cleanly)
        if work["patient_id"].isna().any():
            missing_pid_count = int(work["patient_id"].isna().sum())
            warnings.append(
                f"Dropped {missing_pid_count} row(s) with missing patient identifier."
            )
            work = work[work["patient_id"].notna()].copy()

        clean_records: list[dict[str, Any]] = []
        per_patient_stats: list[PatientPreprocessingStats] = []

        total_raw = len(df)
        total_missing = 0
        total_invalid_ts = 0
        total_invalid_glu = 0
        total_dups = 0
        total_irregular = 0
        total_gaps = 0

        for patient_id, p_df in work.groupby("patient_id", sort=True):
            raw_count = len(p_df)
            missing_dropped = 0
            invalid_ts_dropped = 0
            invalid_glu_dropped = 0

            valid_rows: list[dict[str, Any]] = []
            for _, row in p_df.iterrows():
                raw_ts = row["raw_timestamp"]
                raw_glu = row["raw_glucose"]

                ts_missing = raw_ts is None or pd.isna(raw_ts) or str(raw_ts).strip() == ""
                glu_missing = raw_glu is None or pd.isna(raw_glu) or str(raw_glu).strip() == ""
                if ts_missing or glu_missing:
                    missing_dropped += 1
                    continue

                parsed_ts = parse_timestamp_utc(raw_ts)
                if parsed_ts is None:
                    invalid_ts_dropped += 1
                    continue

                try:
                    raw_glu_val = float(raw_glu)
                except (TypeError, ValueError):
                    invalid_glu_dropped += 1
                    continue

                if np.isnan(raw_glu_val) or np.isinf(raw_glu_val):
                    invalid_glu_dropped += 1
                    continue

                try:
                    unit_norm = normalize_unit_name(str(row["raw_unit"]))
                    glucose_mg_dl = convert_to_mg_dl(raw_glu_val, unit_norm)
                except ValueError:
                    invalid_glu_dropped += 1
                    continue

                if (
                    glucose_mg_dl <= 0
                    or glucose_mg_dl < self.min_valid_mg_dl
                    or glucose_mg_dl > self.max_valid_mg_dl
                ):
                    invalid_glu_dropped += 1
                    continue

                row_sim = bool(row["is_simulated"]) if "is_simulated" in row and pd.notna(row["is_simulated"]) else is_simulated
                row_source = (
                    str(row["data_source"]).strip()
                    if "data_source" in row and pd.notna(row["data_source"]) and str(row["data_source"]).strip()
                    else default_data_source
                )

                valid_rows.append(
                    {
                        "patient_id": str(patient_id),
                        "recorded_at": parsed_ts,
                        "glucose_mg_dl": round(glucose_mg_dl, 2),
                        "raw_glucose_value": round(raw_glu_val, 3),
                        "raw_unit": unit_norm,
                        "source_device": str(row["source_device"]),
                        "data_source": row_source,
                        "dataset_id": (
                            str(row["dataset_id"])
                            if "dataset_id" in row and pd.notna(row["dataset_id"])
                            else None
                        ),
                        "source_provenance": (
                            row["source_provenance"]
                            if "source_provenance" in row and isinstance(row["source_provenance"], dict)
                            else None
                        ),
                        "trend_direction": (
                            str(row["trend_direction"])
                            if "trend_direction" in row and pd.notna(row["trend_direction"])
                            else None
                        ),
                        "trend_arrow": (
                            str(row["trend_arrow"])
                            if "trend_arrow" in row and pd.notna(row["trend_arrow"])
                            else None
                        ),
                        "is_simulated": row_sim,
                        "is_valid": True,
                        "quality_flags": [],
                    }
                )

            # Chronological sorting & duplicate removal per patient
            valid_rows.sort(key=lambda r: (r["recorded_at"], r["source_device"]))

            deduped_rows: list[dict[str, Any]] = []
            seen_keys: set[tuple[datetime, str]] = set()
            duplicates_removed = 0
            for item in valid_rows:
                dedup_key = (item["recorded_at"], item["source_device"])
                if dedup_key in seen_keys:
                    duplicates_removed += 1
                    continue
                seen_keys.add(dedup_key)
                deduped_rows.append(item)

            # Irregular timestamp & missing monitoring interval detection
            gaps: list[CGMGapInterval] = []
            irregular_count = 0
            lower_irreg = self.expected_interval_minutes * 0.5
            upper_irreg = self.expected_interval_minutes * 1.5

            for idx in range(1, len(deduped_rows)):
                prev_item = deduped_rows[idx - 1]
                curr_item = deduped_rows[idx]
                delta_min = (curr_item["recorded_at"] - prev_item["recorded_at"]).total_seconds() / 60.0

                if delta_min > self.gap_threshold_minutes:
                    gaps.append(
                        CGMGapInterval(
                            patient_id=str(patient_id),
                            gap_start=prev_item["recorded_at"],
                            gap_end=curr_item["recorded_at"],
                            duration_minutes=round(delta_min, 2),
                            expected_interval_minutes=self.expected_interval_minutes,
                        )
                    )
                    if "gap_after" not in prev_item["quality_flags"]:
                        prev_item["quality_flags"].append("gap_after")
                    if "gap_before" not in curr_item["quality_flags"]:
                        curr_item["quality_flags"].append("gap_before")
                elif delta_min < lower_irreg or delta_min > upper_irreg:
                    irregular_count += 1
                    curr_item["quality_flags"].append("irregular_interval")

            # Clean empty flag lists to None for compact storage
            for item in deduped_rows:
                if not item["quality_flags"]:
                    item["quality_flags"] = None

            clean_records.extend(deduped_rows)

            total_missing += missing_dropped
            total_invalid_ts += invalid_ts_dropped
            total_invalid_glu += invalid_glu_dropped
            total_dups += duplicates_removed
            total_irregular += irregular_count
            total_gaps += len(gaps)

            per_patient_stats.append(
                PatientPreprocessingStats(
                    patient_id=str(patient_id),
                    raw_records=raw_count,
                    valid_records=len(deduped_rows),
                    missing_values_dropped=missing_dropped,
                    invalid_timestamps_dropped=invalid_ts_dropped,
                    invalid_glucose_dropped=invalid_glu_dropped,
                    duplicates_removed=duplicates_removed,
                    irregular_intervals_flagged=irregular_count,
                    missing_intervals_detected=len(gaps),
                    gaps=gaps,
                    start_time=deduped_rows[0]["recorded_at"] if deduped_rows else None,
                    end_time=deduped_rows[-1]["recorded_at"] if deduped_rows else None,
                )
            )

        report = CGMPreprocessingReport(
            total_raw_records=total_raw,
            total_valid_records=len(clean_records),
            total_missing_values_dropped=total_missing,
            total_invalid_timestamps_dropped=total_invalid_ts,
            total_invalid_glucose_dropped=total_invalid_glu,
            total_duplicates_removed=total_dups,
            total_irregular_intervals_flagged=total_irregular,
            total_missing_intervals_detected=total_gaps,
            patients_processed=[stat.patient_id for stat in per_patient_stats],
            per_patient_stats=per_patient_stats,
            warnings=warnings,
        )
        return PreprocessedCGMResult(clean_records=clean_records, report=report)

    @staticmethod
    def detect_gaps_in_series(
        timestamps: list[datetime],
        patient_id: str,
        expected_interval_minutes: int = 5,
        gap_threshold_minutes: int = 15,
    ) -> list[CGMGapInterval]:
        """Detect missing monitoring intervals in an already-persisted patient CGM timeline."""
        if len(timestamps) < 2:
            return []
        ordered = sorted(timestamps)
        gaps: list[CGMGapInterval] = []
        for idx in range(1, len(ordered)):
            delta_min = (ordered[idx] - ordered[idx - 1]).total_seconds() / 60.0
            if delta_min > gap_threshold_minutes:
                gaps.append(
                    CGMGapInterval(
                        patient_id=patient_id,
                        gap_start=ordered[idx - 1],
                        gap_end=ordered[idx],
                        duration_minutes=round(delta_min, 2),
                        expected_interval_minutes=expected_interval_minutes,
                    )
                )
        return gaps

    @staticmethod
    def compute_glycemic_metrics(glucose_values: list[float]) -> GlycemicMetricsSummary:
        """Compute clinical CGM glycemic variability metrics without fabricating data."""
        if not glucose_values:
            return GlycemicMetricsSummary(reading_count=0)

        arr = np.asarray(glucose_values, dtype=float)
        mean_val = float(np.mean(arr))
        std_val = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        cv_val = (std_val / mean_val * 100.0) if mean_val > 0 else 0.0

        tir = float(np.mean((arr >= 70.0) & (arr <= 180.0)) * 100.0)
        tbr = float(np.mean(arr < 70.0) * 100.0)
        tar = float(np.mean(arr > 180.0) * 100.0)

        # Bergenstal et al. Glucose Management Indicator (GMI)
        gmi = 3.31 + (0.02392 * mean_val)
        # Wojcicki J-index: 0.001 * (mean + SD)^2
        j_index = 0.001 * ((mean_val + std_val) ** 2)

        # Verify Scikit-learn StandardScaler pipeline compatibility for downstream ML features
        scaler = StandardScaler()
        scaled = scaler.fit_transform(arr.reshape(-1, 1))
        zscore_ready = bool(np.isfinite(scaled).all())

        return GlycemicMetricsSummary(
            reading_count=len(arr),
            mean_mg_dl=round(mean_val, 2),
            std_mg_dl=round(std_val, 2),
            cv_percent=round(cv_val, 2),
            min_mg_dl=round(float(np.min(arr)), 2),
            max_mg_dl=round(float(np.max(arr)), 2),
            time_in_range_70_180_pct=round(tir, 2),
            time_below_70_pct=round(tbr, 2),
            time_above_180_pct=round(tar, 2),
            estimated_gmi_percent=round(gmi, 2),
            j_index=round(j_index, 2),
            scaled_mean_zscore_ready=zscore_ready,
        )
