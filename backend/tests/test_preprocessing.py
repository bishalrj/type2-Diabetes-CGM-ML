"""Unit tests for the CGM preprocessing pipeline and glycemic metrics."""

from datetime import datetime, timezone

import pytest

from app.services.preprocessing import CGMPreprocessor


def test_preprocessing_handles_missing_invalid_duplicates_and_sorting() -> None:
    """Verify missing values, invalid glucoses, duplicates, and sorting per patient."""
    raw_records = [
        # Out-of-order valid readings for P1
        {"patient_id": "P1", "timestamp": "2026-11-01T08:10:00Z", "glucose": 115.0, "device": "Dexcom"},
        {"patient_id": "P1", "timestamp": "2026-11-01T08:00:00Z", "glucose": 100.0, "device": "Dexcom"},
        # Exact duplicate for P1
        {"patient_id": "P1", "timestamp": "2026-11-01T08:00:00Z", "glucose": 100.0, "device": "Dexcom"},
        # Missing glucose
        {"patient_id": "P1", "timestamp": "2026-11-01T08:05:00Z", "glucose": None, "device": "Dexcom"},
        # Invalid timestamp
        {"patient_id": "P1", "timestamp": "not-a-date", "glucose": 110.0, "device": "Dexcom"},
        # Invalid glucose values (too low, negative, too high, non-numeric)
        {"patient_id": "P1", "timestamp": "2026-11-01T08:15:00Z", "glucose": 10.0, "device": "Dexcom"},
        {"patient_id": "P1", "timestamp": "2026-11-01T08:20:00Z", "glucose": -20.0, "device": "Dexcom"},
        {"patient_id": "P1", "timestamp": "2026-11-01T08:25:00Z", "glucose": 720.0, "device": "Dexcom"},
        {"patient_id": "P1", "timestamp": "2026-11-01T08:30:00Z", "glucose": "err", "device": "Dexcom"},
        # Valid reading after a 25-minute gap from 08:10 -> 08:35
        {"patient_id": "P1", "timestamp": "2026-11-01T08:35:00Z", "glucose": 130.0, "device": "Dexcom"},
        # Separate patient P2 with identical timestamp as P1 (must NOT be deduplicated across patients)
        {"patient_id": "P2", "timestamp": "2026-11-01T08:00:00Z", "glucose": 145.0, "device": "Libre"},
        {"patient_id": "P2", "timestamp": "2026-11-01T08:05:00Z", "glucose": 150.0, "device": "Libre"},
    ]

    preprocessor = CGMPreprocessor()
    result = preprocessor.preprocess_records(raw_records)
    report = result.report

    assert report.total_raw_records == 12
    assert report.total_valid_records == 5
    assert report.total_missing_values_dropped == 1
    assert report.total_invalid_timestamps_dropped == 1
    assert report.total_invalid_glucose_dropped == 4
    assert report.total_duplicates_removed == 1
    assert report.total_missing_intervals_detected == 1
    assert report.patients_processed == ["P1", "P2"]

    p1_records = [r for r in result.clean_records if r["patient_id"] == "P1"]
    p2_records = [r for r in result.clean_records if r["patient_id"] == "P2"]
    assert len(p1_records) == 3
    assert len(p2_records) == 2

    # Chronological order verified
    assert p1_records[0]["recorded_at"] < p1_records[1]["recorded_at"] < p1_records[2]["recorded_at"]
    assert "gap_after" in (p1_records[1]["quality_flags"] or [])
    assert "gap_before" in (p1_records[2]["quality_flags"] or [])


def test_preprocessing_mmol_conversion_and_irregular_timestamps() -> None:
    """Verify mmol/L conversion and flagging of irregular sub-15-min intervals."""
    raw_records = [
        {"patient_id": "P_MMOL", "recorded_at": "2026-11-01T08:00:00Z", "glucose": 5.5, "unit": "mmol/L"},
        {"patient_id": "P_MMOL", "recorded_at": "2026-11-01T08:11:00Z", "glucose": 6.0, "unit": "mmol/L"},
    ]

    preprocessor = CGMPreprocessor()
    result = preprocessor.preprocess_records(raw_records)

    assert len(result.clean_records) == 2
    assert result.clean_records[0]["glucose_mg_dl"] == pytest.approx(99.1, abs=0.1)
    assert result.clean_records[1]["glucose_mg_dl"] == pytest.approx(108.11, abs=0.1)
    assert result.report.total_irregular_intervals_flagged == 1
    assert "irregular_interval" in (result.clean_records[1]["quality_flags"] or [])


def test_glycemic_metrics_computation() -> None:
    """Verify glycemic summary metrics and empty-input behavior."""
    empty_metrics = CGMPreprocessor.compute_glycemic_metrics([])
    assert empty_metrics.reading_count == 0
    assert empty_metrics.mean_mg_dl is None

    values = [90.0, 110.0, 140.0, 190.0, 65.0]
    metrics = CGMPreprocessor.compute_glycemic_metrics(values)
    assert metrics.reading_count == 5
    assert metrics.mean_mg_dl == pytest.approx(119.0, abs=0.01)
    assert metrics.time_in_range_70_180_pct == pytest.approx(60.0, abs=0.01)
    assert metrics.time_below_70_pct == pytest.approx(20.0, abs=0.01)
    assert metrics.time_above_180_pct == pytest.approx(20.0, abs=0.01)
    assert metrics.scaled_mean_zscore_ready is True
