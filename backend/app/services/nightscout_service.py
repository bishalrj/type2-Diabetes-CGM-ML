"""Nightscout REST API client with environment-based authentication."""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime
from typing import Any, Optional

import httpx

from app.config import Settings, get_settings
from app.utils.datetime_utils import ensure_utc, parse_timestamp_utc

logger = logging.getLogger(__name__)


class NightscoutConfigurationError(RuntimeError):
    """Raised when Nightscout integration is invoked without required configuration."""


class NightscoutAPIError(RuntimeError):
    """Raised when the Nightscout REST API returns an error or invalid response."""


class NightscoutService:
    """Client for retrieving CGM entries and status from a Nightscout instance."""

    DIRECTION_ARROWS = {
        "DoubleUp": "⇈",
        "SingleUp": "↑",
        "FortyFiveUp": "↗",
        "Flat": "→",
        "FortyFiveDown": "↘",
        "SingleDown": "↓",
        "DoubleDown": "⇊",
    }

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    @property
    def is_configured(self) -> bool:
        """Return True if Nightscout base URL is configured."""
        return bool(self.settings.nightscout_base_url)

    def _build_auth_headers_and_params(self) -> tuple[dict[str, str], dict[str, Any]]:
        """
        Build Nightscout authentication headers/params from environment variables.
        Nightscout expects SHA-1 hex digest of API_SECRET in the 'api-secret' header,
        or a readable token via the 'token' query parameter.
        """
        headers: dict[str, str] = {"Accept": "application/json"}
        params: dict[str, Any] = {}

        if self.settings.nightscout_api_secret:
            hashed_secret = hashlib.sha1(
                self.settings.nightscout_api_secret.encode("utf-8")
            ).hexdigest()
            headers["api-secret"] = hashed_secret

        if self.settings.nightscout_api_token:
            params["token"] = self.settings.nightscout_api_token

        return headers, params

    async def check_status(self) -> tuple[bool, str]:
        """Check whether the configured Nightscout server is reachable."""
        if not self.is_configured:
            return False, "Nightscout URL is not configured (NIGHTSCOUT_BASE_URL is empty)."

        headers, params = self._build_auth_headers_and_params()
        url = f"{self.settings.nightscout_base_url}/api/v1/status.json"

        try:
            async with httpx.AsyncClient(timeout=self.settings.nightscout_timeout_seconds) as client:
                response = await client.get(url, headers=headers, params=params)
                response.raise_for_status()
                payload = response.json()
                server_name = payload.get("name", "Nightscout")
                version = payload.get("version", "unknown")
                return True, f"Connected to {server_name} (v{version})."
        except httpx.HTTPStatusError as exc:
            msg = f"Nightscout HTTP error {exc.response.status_code} while checking status."
            logger.warning(msg)
            return False, msg
        except Exception as exc:
            msg = f"Nightscout unreachable: {exc}"
            logger.warning(msg)
            return False, msg

    async def fetch_entries(
        self,
        patient_id: str,
        count: Optional[int] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> list[dict[str, Any]]:
        """
        Fetch SGV glucose entries from Nightscout `/api/v1/entries.json`
        and normalize them into canonical CGM records.
        """
        if not self.is_configured:
            raise NightscoutConfigurationError(
                "NIGHTSCOUT_BASE_URL is not configured. Set Nightscout environment variables "
                "or use mode='simulated' for demonstration data."
            )

        headers, params = self._build_auth_headers_and_params()
        params["count"] = count or self.settings.nightscout_default_count

        if start_time is not None:
            params["find[dateString][$gte]"] = ensure_utc(start_time).isoformat()
        if end_time is not None:
            params["find[dateString][$lte]"] = ensure_utc(end_time).isoformat()

        url = f"{self.settings.nightscout_base_url}/api/v1/entries.json"
        try:
            async with httpx.AsyncClient(timeout=self.settings.nightscout_timeout_seconds) as client:
                response = await client.get(url, headers=headers, params=params)
                response.raise_for_status()
                raw_entries = response.json()
        except httpx.HTTPStatusError as exc:
            raise NightscoutAPIError(
                f"Nightscout API returned HTTP {exc.response.status_code}: {exc.response.text}"
            ) from exc
        except Exception as exc:
            raise NightscoutAPIError(f"Failed to fetch Nightscout entries: {exc}") from exc

        if not isinstance(raw_entries, list):
            raise NightscoutAPIError("Unexpected Nightscout response format; expected a JSON array.")

        normalized: list[dict[str, Any]] = []
        for entry in raw_entries:
            if not isinstance(entry, dict):
                continue
            glucose_val = entry.get("sgv") if entry.get("sgv") is not None else entry.get("mbg")
            ts_raw = entry.get("dateString") or entry.get("date")
            parsed_ts = parse_timestamp_utc(ts_raw)
            direction = entry.get("direction")

            normalized.append(
                {
                    "patient_id": patient_id,
                    "recorded_at": parsed_ts or ts_raw,
                    "glucose_mg_dl": glucose_val,
                    "raw_unit": "mg/dL",
                    "source_device": str(entry.get("device") or "Nightscout"),
                    "data_source": "nightscout",
                    "trend_direction": direction,
                    "trend_arrow": self.DIRECTION_ARROWS.get(str(direction), None),
                    "is_simulated": False,
                }
            )

        return normalized
