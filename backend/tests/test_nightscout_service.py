"""Unit tests for NightscoutService authentication and REST API parsing."""

import hashlib
from unittest.mock import AsyncMock, patch

import pytest

from app.config import Settings
from app.services.nightscout_service import NightscoutConfigurationError, NightscoutService


@pytest.mark.asyncio
async def test_nightscout_auth_headers_and_entry_parsing() -> None:
    """Verify SHA-1 api-secret hashing, token param, and SGV entry normalization."""
    settings = Settings(
        nightscout_base_url="https://demo-nightscout.example.com/",
        nightscout_api_secret="my-super-secret",
        nightscout_api_token="reader-token",
    )
    service = NightscoutService(settings=settings)
    assert service.is_configured is True

    headers, params = service._build_auth_headers_and_params()
    expected_hash = hashlib.sha1(b"my-super-secret").hexdigest()
    assert headers["api-secret"] == expected_hash
    assert params["token"] == "reader-token"

    mock_payload = [
        {
            "sgv": 132,
            "dateString": "2026-11-02T12:00:00.000Z",
            "device": "xDrip-DexcomG6",
            "direction": "SingleUp",
        }
    ]

    class FakeResponse:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> list[dict]:
            return mock_payload

    with patch("app.services.nightscout_service.httpx.AsyncClient") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__aenter__.return_value
        mock_client.get = AsyncMock(return_value=FakeResponse())

        entries = await service.fetch_entries(patient_id="ns_p1", count=10)
        assert len(entries) == 1
        assert entries[0]["patient_id"] == "ns_p1"
        assert entries[0]["glucose_mg_dl"] == 132
        assert entries[0]["source_device"] == "xDrip-DexcomG6"
        assert entries[0]["trend_arrow"] == "↑"
        assert entries[0]["is_simulated"] is False


@pytest.mark.asyncio
async def test_nightscout_requires_base_url() -> None:
    """Verify NightscoutService raises NightscoutConfigurationError when unconfigured."""
    settings = Settings(nightscout_base_url="")
    service = NightscoutService(settings=settings)
    assert service.is_configured is False

    with pytest.raises(NightscoutConfigurationError):
        await service.fetch_entries(patient_id="ns_p1")
