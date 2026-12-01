"""Integration tests for all FastAPI endpoints, CSV uploads, Nightscout sync, and status."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.main import app
from app.routers.cgm import get_nightscout_service
from app.services.nightscout_service import NightscoutConfigurationError


class MockNightscoutService:
    """Mock Nightscout REST client returning realistic SGV entries."""

    is_configured = True

    async def check_status(self) -> tuple[bool, str]:
        return True, "Connected to MockNightscout (v15.0.0)."

    async def fetch_entries(
        self,
        patient_id: str,
        count: int = 288,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> list[dict[str, Any]]:
        return [
            {
                "patient_id": patient_id,
                "recorded_at": datetime(2026, 11, 2, 10, 0, tzinfo=timezone.utc),
                "glucose_mg_dl": 118.0,
                "raw_unit": "mg/dL",
                "source_device": "Dexcom-G7-Mock",
                "data_source": "nightscout",
                "trend_direction": "Flat",
                "trend_arrow": "→",
                "is_simulated": False,
            },
            {
                "patient_id": patient_id,
                "recorded_at": datetime(2026, 11, 2, 10, 5, tzinfo=timezone.utc),
                "glucose_mg_dl": 122.0,
                "raw_unit": "mg/dL",
                "source_device": "Dexcom-G7-Mock",
                "data_source": "nightscout",
                "trend_direction": "FortyFiveUp",
                "trend_arrow": "↗",
                "is_simulated": False,
            },
        ]


class UnconfiguredNightscoutService:
    """Mock Nightscout client simulating missing env configuration."""

    is_configured = False

    async def check_status(self) -> tuple[bool, str]:
        return False, "Not configured."

    async def fetch_entries(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        raise NightscoutConfigurationError("NIGHTSCOUT_BASE_URL is not configured.")


def test_health_endpoint(client: TestClient) -> None:
    """GET /health returns healthy status and DB connectivity."""
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["database_connected"] is True


def test_csv_upload_readings_latest_and_history_endpoints(client: TestClient) -> None:
    """End-to-end test for CSV upload, readings query, latest, and patient history."""
    sample_csv = Path(__file__).resolve().parents[1] / "datasets" / "synthetic_cgm_sample.csv"
    with sample_csv.open("rb") as fh:
        upload_resp = client.post(
            "/api/cgm/upload",
            files={"file": ("synthetic_cgm_sample.csv", fh, "text/csv")},
            data={"source_device": "CSV-Test", "unit": "mg/dL", "is_simulated": "true"},
        )

    assert upload_resp.status_code == 201
    upload_data = upload_resp.json()
    assert upload_data["status"] == "success"
    assert upload_data["records_persisted"] == 22
    assert upload_data["preprocessing_report"]["total_missing_intervals_detected"] == 1

    # Re-uploading identical file deduplicates against DB
    with sample_csv.open("rb") as fh:
        reupload_resp = client.post(
            "/api/cgm/upload",
            files={"file": ("synthetic_cgm_sample.csv", fh, "text/csv")},
        )
    assert reupload_resp.status_code == 201
    assert reupload_resp.json()["records_persisted"] == 0
    assert reupload_resp.json()["records_skipped_existing"] == 22

    # GET /api/cgm/readings
    readings_resp = client.get("/api/cgm/readings", params={"patient_id": "demo_patient_01"})
    assert readings_resp.status_code == 200
    readings_data = readings_resp.json()
    assert readings_data["total"] == 12
    assert all(r["patient_id"] == "demo_patient_01" for r in readings_data["readings"])

    # GET /api/cgm/latest (per patient)
    latest_resp = client.get("/api/cgm/latest")
    assert latest_resp.status_code == 200
    assert latest_resp.json()["count"] == 2

    # GET /api/cgm/history (patient-separated with gap detection & metrics)
    history_resp = client.get("/api/cgm/history", params={"patient_id": "demo_patient_01"})
    assert history_resp.status_code == 200
    history_data = history_resp.json()
    assert history_data["total_readings"] == 12
    assert len(history_data["missing_intervals"]) == 1
    assert history_data["missing_intervals"][0]["duration_minutes"] == 25.0
    assert history_data["metrics"]["mean_mg_dl"] is not None

    # Unknown patient history returns 404
    missing_resp = client.get("/api/cgm/history", params={"patient_id": "nonexistent_patient"})
    assert missing_resp.status_code == 404


def test_cgm_sync_simulated_and_nightscout_and_status(client: TestClient) -> None:
    """Test POST /api/cgm/sync for simulated & Nightscout modes and GET /api/cgm/status."""
    # 1. Simulated demo sync
    sim_resp = client.post(
        "/api/cgm/sync",
        json={
            "mode": "simulated",
            "patient_id": "sim_demo_01",
            "count": 24,
            "profile": "prediabetic",
            "seed": 42,
        },
    )
    assert sim_resp.status_code == 200
    sim_data = sim_resp.json()
    assert sim_data["is_simulated"] is True
    assert sim_data["records_persisted"] == 24

    # Simulated patient must NOT have a confirmed diagnosis
    patient_resp = client.get("/api/patients/sim_demo_01")
    assert patient_resp.status_code == 200
    assert patient_resp.json()["label_confirmed"] is False
    assert patient_resp.json()["confirmed_diagnosis"] is None

    # 2. Mocked Nightscout sync
    app.dependency_overrides[get_nightscout_service] = lambda: MockNightscoutService()
    ns_resp = client.post(
        "/api/cgm/sync",
        json={"mode": "nightscout", "patient_id": "ns_patient_01", "count": 50},
    )
    assert ns_resp.status_code == 200
    ns_data = ns_resp.json()
    assert ns_data["is_simulated"] is False
    assert ns_data["records_persisted"] == 2

    # Status endpoint reflects both real and simulated counts + Nightscout status
    status_resp = client.get("/api/cgm/status")
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["total_cgm_readings"] == 26
    assert status_data["real_cgm_readings"] == 2
    assert status_data["simulated_cgm_readings"] == 24
    assert status_data["nightscout_reachable"] is True

    # 3. Unconfigured Nightscout returns 400 cleanly
    app.dependency_overrides[get_nightscout_service] = lambda: UnconfiguredNightscoutService()
    unconf_resp = client.post(
        "/api/cgm/sync",
        json={"mode": "nightscout", "patient_id": "ns_patient_01"},
    )
    assert unconf_resp.status_code == 400


def test_clinical_dataset_import_endpoint_and_validation_errors(client: TestClient) -> None:
    """Test POST /api/datasets/import and GET /api/datasets/mappings."""
    mappings_resp = client.get("/api/datasets/mappings")
    assert mappings_resp.status_code == 200
    assert "ShanghaiT2DM" in mappings_resp.json()

    sample_path = Path(__file__).resolve().parents[1] / "datasets" / "shanghai_t2dm_sample.csv"
    with sample_path.open("rb") as fh:
        imp_resp = client.post(
            "/api/datasets/import",
            files={"file": ("shanghai_t2dm_sample.csv", fh, "text/csv")},
            data={"preset_name": "ShanghaiT2DM"},
        )
    assert imp_resp.status_code == 201
    imp_data = imp_resp.json()
    assert imp_data["patients_upserted"] == 3
    assert imp_data["cgm_records_persisted"] == 4

    # Invalid empty upload rejected cleanly
    empty_resp = client.post(
        "/api/cgm/upload",
        files={"file": ("empty.csv", b"", "text/csv")},
    )
    assert empty_resp.status_code == 400
