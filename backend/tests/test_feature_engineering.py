"""Unit tests for CGM statistical, temporal, clinical, and window-based feature engineering."""

from datetime import datetime, timedelta, timezone

import pytest

from app.ml.feature_engineering import CGMFeatureExtractor


def _make_cgm_stream(
    start: datetime,
    hours: int,
    interval_minutes: int = 15,
    day_val: float = 135.0,
    night_val: float = 105.0,
) -> list[dict]:
    readings = []
    steps = int((hours * 60) / interval_minutes)
    for idx in range(steps):
        ts = start + timedelta(minutes=idx * interval_minutes)
        is_night = 0 <= ts.hour < 6
        base = night_val if is_night else day_val
        # Add mild oscillation for excursion & ROC metrics
        wave = 18.0 if (idx % 12 in (3, 4)) else 0.0
        readings.append({"recorded_at": ts, "glucose_mg_dl": base + wave})
    return readings


def test_24h_and_7d_window_extraction_and_clinical_metrics() -> None:
    """Verify full statistical, temporal, clinical CGM, and 7d window features."""
    start = datetime(2026, 10, 1, 0, 0, tzinfo=timezone.utc)
    readings = _make_cgm_stream(start, hours=168, interval_minutes=15, day_val=145.0, night_val=102.0)

    extractor = CGMFeatureExtractor()
    result = extractor.extract_patient_features(
        readings=readings,
        clinical_inputs={"age": 54, "bmi": 28.3, "family_history_diabetes": True},
    )

    feats = result.features
    assert result.quality_tier == "sufficient"
    assert result.coverage_24h.meets_min_coverage is True
    assert result.coverage_7d.meets_min_coverage is True
    assert feats["w7d_available"] == 1.0
    assert feats["w7d_mean_glucose"] is not None

    # Statistical & clinical metrics
    assert feats["mean_glucose"] > 100.0
    assert feats["p10_glucose"] <= feats["p25_glucose"] <= feats["median_glucose"] <= feats["p75_glucose"] <= feats["p90_glucose"]
    assert feats["tir_70_180_pct"] is not None
    assert feats["tight_tir_70_140_pct"] is not None
    assert feats["lbgi"] >= 0.0
    assert feats["hbgi"] >= 0.0

    # Temporal features
    assert feats["morning_mean_glucose"] is not None
    assert feats["nighttime_mean_glucose"] is not None
    assert feats["overnight_glucose_std"] is not None
    assert feats["day_night_mean_diff"] > 0.0

    # Clinical inputs preserved without inventing missing fields
    assert feats["age"] == 54.0
    assert feats["bmi"] == pytest.approx(28.3)
    assert feats["family_history_diabetes"] == 1.0
    assert feats["hba1c_percent"] is None
    assert "hba1c_percent" in result.missing_clinical_fields
    assert "age" in result.provided_clinical_fields


def test_missing_overnight_and_insufficient_7d_not_fabricated() -> None:
    """Verify missing temporal sub-windows and short streams are not fabricated."""
    start = datetime(2026, 10, 1, 9, 0, tzinfo=timezone.utc)
    # Only 6 hours of daytime data (09:00 to 15:00)
    readings = _make_cgm_stream(start, hours=6, interval_minutes=15, day_val=120.0)

    extractor = CGMFeatureExtractor()
    result = extractor.extract_patient_features(readings=readings, clinical_inputs=None)

    assert result.coverage_24h.meets_min_coverage is False
    assert result.coverage_24h.has_nighttime_data is False
    assert result.features["nighttime_mean_glucose"] is None
    assert result.features["overnight_glucose_std"] is None
    assert result.features["w7d_available"] == 0.0
    assert result.features["w7d_mean_glucose"] is None
    assert result.features["clinical_features_present_count"] == 0.0


def test_non_overlapping_windows_prevent_leakage() -> None:
    """Verify non-overlapping 24h window slicing produces disjoint observation windows."""
    start = datetime(2026, 10, 1, 0, 0, tzinfo=timezone.utc)
    readings = _make_cgm_stream(start, hours=72, interval_minutes=15)

    extractor = CGMFeatureExtractor()
    windows = extractor.extract_non_overlapping_windows(readings=readings, window_hours=24)

    assert len(windows) == 3
    assert windows[0].coverage_24h.end_time < windows[1].coverage_24h.start_time
    assert windows[1].coverage_24h.end_time < windows[2].coverage_24h.start_time
