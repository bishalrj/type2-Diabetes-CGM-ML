"""Tests for multi-source CGM adapters, unified schema, provenance, and Simulation API."""

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.services.adapters import (
    NightscoutAdapter,
    PublicDatasetAdapter,
    SyntheticCGMAdapter,
)
from app.services.cgm_simulator import generate_simulated_cgm_records
from app.services.simulation_service import simulation_manager


def test_public_dataset_adapter_preserves_provenance_timestamps_and_units() -> None:
    """Verify PublicDatasetAdapter normalizes to UnifiedCGMRecord while preserving provenance."""
    csv_bytes = (
        b"patient_id,timestamp,glucose_value,unit,Diagnosis\n"
        b"PUB_101,2026-10-05T08:00:00+05:30,6.1,mmol/L,T2DM\n"
        b"PUB_101,2026-10-05T08:05:00Z,115.0,mg/dL,T2DM\n"
    )
    adapter = PublicDatasetAdapter()
    result = adapter.load_bytes(
        file_bytes=csv_bytes,
        filename="public_sample.csv",
        dataset_name="PublicCohortA",
    )

    assert result.source_type == "public_dataset"
    assert result.is_synthetic is False
    assert result.dataset_id.startswith("PublicCohortA:")
    assert len(result.records) == 2

    rec0 = result.records[0]
    assert rec0.patient_id == "PUB_101"
    assert rec0.timestamp == datetime(2026, 10-0, 5, 2, 30, tzinfo=timezone.utc)
    assert rec0.glucose_value == pytest.approx(6.1 * 18.0182, abs=0.05)
    assert rec0.glucose_unit == "mg/dL"
    assert rec0.source_type == "public_dataset"
    assert rec0.is_synthetic is False
    assert rec0.original_timestamp == "2026-10-05T08:00:00+05:30"
    assert rec0.provenance["original_label"] == "T2DM"
    assert "sha256" in result.provenance


@pytest.mark.asyncio
async def test_nightscout_adapter_pagination_and_unified_schema() -> None:
    """Verify NightscoutAdapter handles multi-page pagination and produces non-synthetic UnifiedCGMRecord."""

    class PagedNightscoutService:
        is_configured = True

        async def fetch_entries(
            self,
            patient_id: str,
            count: int = 200,
            start_time: datetime | None = None,
            end_time: datetime | None = None,
        ) -> list[dict[str, Any]]:
            base = end_time or datetime(2026, 11, 5, 12, 0, tzinfo=timezone.utc)
            # Return `count` entries stepping backward 5 minutes each
            return [
                {
                    "patient_id": patient_id,
                    "recorded_at": base - timedelta(minutes=5 * (i + 1)),
                    "glucose_mg_dl": 120.0 + i,
                    "source_device": "Nightscout-Dexcom",
                    "trend_direction": "Flat",
                    "trend_arrow": "→",
                }
                for i in range(count)
            ]

    adapter = NightscoutAdapter(nightscout_service=PagedNightscoutService())  # type: ignore[arg-type]
    result = await adapter.fetch_paginated(patient_id="ns_p9", total_count=5, page_size=2)

    assert result.source_type == "nightscout"
    assert result.is_synthetic is False
    assert result.provenance["pages_fetched"] == 3
    assert len(result.records) == 5
    assert all(r.source_type == "nightscout" and not r.is_synthetic for r in result.records)


def test_synthetic_simulator_and_adapter_missing_dropouts_and_profiles() -> None:
    """Verify physiological CGM simulator models 5-min cadence, dropouts, and strict synthetic flag."""
    recs = generate_simulated_cgm_records(
        patient_id="sim_var_test",
        count=100,
        interval_minutes=5,
        profile="high_variability",
        missing_rate=0.20,
        seed=7,
    )
    # With 20% missing rate over 100 steps, fewer than 100 readings should be emitted
    assert 60 <= len(recs) < 100
    assert all(r["is_simulated"] is True for r in recs)

    adapter = SyntheticCGMAdapter()
    res = adapter.generate(
        patient_id="sim_var_test",
        count=24,
        variability_pattern="normoglycemic",
        missing_rate=0.0,
        seed=42,
    )
    assert res.is_synthetic is True
    assert len(res.records) == 24
    assert all(r.source_type == "synthetic_simulation" and r.is_synthetic for r in res.records)


def test_simulation_api_and_unified_endpoint(client: TestClient, db_session: Session, monkeypatch) -> None:
    """Verify /api/simulation/{configure,start,status,readings,stop} and /api/cgm/unified."""
    # Prevent background loop from creating an extra session against production DB URL
    monkeypatch.setattr(simulation_manager, "_run_loop", lambda: asyncio.sleep(0.05))

    cfg_resp = client.post(
        "/api/simulation/configure",
        json={
            "patient_id": "sim_api_p1",
            "interval_minutes": 5,
            "variability_pattern": "t2dm_early",
            "speed_multiplier": 600.0,
            "missing_rate": 0.0,
            "seed_history_count": 12,
            "seed": 123,
        },
    )
    assert cfg_resp.status_code == 200
    cfg_body = cfg_resp.json()
    assert cfg_body["speed_multiplier"] == 600.0
    assert cfg_body["tick_interval_seconds"] == pytest.approx(0.5, abs=0.01)

    start_resp = client.post("/api/simulation/start")
    assert start_resp.status_code == 200
    start_body = start_resp.json()
    assert start_body["is_running"] is True
    assert start_body["is_synthetic"] is True
    assert start_body["readings_generated"] == 12

    status_resp = client.get("/api/simulation/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["patient_id"] == "sim_api_p1"

    readings_resp = client.get("/api/simulation/readings", params={"patient_id": "sim_api_p1"})
    assert readings_resp.status_code == 200
    r_body = readings_resp.json()
    assert r_body["count"] == 12
    assert r_body["is_synthetic"] is True
    assert r_body["readings"][0]["source_type"] == "synthetic_simulation"

    unified_resp = client.get(
        "/api/cgm/unified",
        params={"source_type": "synthetic_simulation", "patient_id": "sim_api_p1"},
    )
    assert unified_resp.status_code == 200
    assert unified_resp.json()["total"] == 12

    stop_resp = client.post("/api/simulation/stop")
    assert stop_resp.status_code == 200
    assert stop_resp.json()["is_running"] is False
