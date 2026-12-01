"""Nightscout REST API adapter with pagination, timestamp normalization, and graceful fallback."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from app.schemas.sources import UnifiedCGMRecord
from app.services.adapters.base import AdapterResult, CGMSourceAdapter
from app.services.nightscout_service import NightscoutService
from app.utils.datetime_utils import ensure_utc


class NightscoutAdapter(CGMSourceAdapter):
    """Retrieves Nightscout SGV entries with cursor pagination and maps them to UnifiedCGMRecord."""

    source_type = "nightscout"

    def __init__(self, nightscout_service: Optional[NightscoutService] = None) -> None:
        self.service = nightscout_service or NightscoutService()

    async def fetch_paginated(
        self,
        patient_id: str,
        total_count: int = 288,
        page_size: int = 200,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        dataset_id: str = "nightscout_rest_api",
    ) -> AdapterResult:
        """
        Fetch Nightscout glucose entries across multiple cursor-paginated pages
        (`find[dateString][$lt]`) while preserving source metadata.
        """
        collected: list[dict[str, Any]] = []
        seen_ts: set[str] = set()
        cursor_end = end_time
        pages_fetched = 0

        while len(collected) < total_count:
            batch_limit = min(page_size, total_count - len(collected))
            batch = await self.service.fetch_entries(
                patient_id=patient_id,
                count=batch_limit,
                start_time=start_time,
                end_time=cursor_end,
            )
            pages_fetched += 1
            if not batch:
                break

            oldest_dt: Optional[datetime] = None
            added_this_page = 0
            for item in batch:
                ts_val = item.get("recorded_at")
                if not isinstance(ts_val, datetime):
                    continue
                ts_utc = ensure_utc(ts_val)
                key = ts_utc.isoformat()
                if key in seen_ts:
                    continue
                seen_ts.add(key)
                collected.append(item)
                added_this_page += 1
                if oldest_dt is None or ts_utc < oldest_dt:
                    oldest_dt = ts_utc

            if len(batch) < batch_limit or added_this_page == 0 or oldest_dt is None:
                break
            cursor_end = oldest_dt

        records: list[UnifiedCGMRecord] = []
        fetched_at = datetime.now(timezone.utc).isoformat()
        for entry in collected:
            glu = entry.get("glucose_mg_dl")
            ts_val = entry.get("recorded_at")
            if glu is None or not isinstance(ts_val, datetime):
                continue
            try:
                glu_num = float(glu)
            except (TypeError, ValueError):
                continue
            if glu_num <= 0:
                continue

            records.append(
                UnifiedCGMRecord(
                    patient_id=patient_id,
                    timestamp=ensure_utc(ts_val),
                    glucose_value=round(glu_num, 2),
                    glucose_unit="mg/dL",
                    source_type="nightscout",
                    dataset_id=dataset_id,
                    is_synthetic=False,
                    original_timestamp=ensure_utc(ts_val).isoformat(),
                    source_device=str(entry.get("source_device") or "Nightscout"),
                    trend_direction=entry.get("trend_direction"),
                    trend_arrow=entry.get("trend_arrow"),
                    provenance={
                        "source_type": "nightscout",
                        "dataset_id": dataset_id,
                        "fetched_at": fetched_at,
                        "pages_fetched": pages_fetched,
                    },
                )
            )

        return AdapterResult(
            source_type="nightscout",
            dataset_id=dataset_id,
            is_synthetic=False,
            records=records,
            provenance={
                "source_type": "nightscout",
                "dataset_id": dataset_id,
                "pages_fetched": pages_fetched,
                "records_fetched": len(records),
                "fetched_at": fetched_at,
            },
        )

    def to_unified_dict_list(self, result: AdapterResult) -> list[dict[str, Any]]:
        return [
            {
                "patient_id": r.patient_id,
                "recorded_at": r.timestamp,
                "glucose_mg_dl": r.glucose_value,
                "raw_glucose_value": r.glucose_value,
                "raw_unit": r.glucose_unit,
                "source_device": r.source_device or "Nightscout",
                "data_source": "nightscout",
                "dataset_id": r.dataset_id,
                "source_provenance": r.provenance,
                "trend_direction": r.trend_direction,
                "trend_arrow": r.trend_arrow,
                "is_simulated": False,
            }
            for r in result.records
        ]
