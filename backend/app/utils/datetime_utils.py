"""Timestamp parsing and timezone normalization utilities."""

from datetime import datetime, timezone
from typing import Any

import pandas as pd


def parse_timestamp_utc(value: Any) -> datetime | None:
    """
    Parse ISO-8601 strings, common date formats, or epoch ms/s into UTC-aware datetime.
    Returns None if the input cannot be parsed cleanly.
    """
    if value is None:
        return None

    if isinstance(value, float) and pd.isna(value):
        return None

    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    # Numeric epoch seconds or milliseconds
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        if numeric > 1e12:  # epoch milliseconds
            numeric /= 1000.0
        try:
            return datetime.fromtimestamp(numeric, tz=timezone.utc)
        except (OSError, OverflowError, ValueError):
            return None

    text = str(value).strip()
    if not text or text.lower() in {"nan", "nat", "none", "null"}:
        return None

    # Numeric string epoch
    try:
        numeric = float(text)
        if numeric > 1e12:
            numeric /= 1000.0
        if numeric > 1e8:
            return datetime.fromtimestamp(numeric, tz=timezone.utc)
    except ValueError:
        pass

    parsed = pd.to_datetime(text, utc=True, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.to_pydatetime()


def ensure_utc(dt: datetime) -> datetime:
    """Ensure a datetime object is timezone-aware in UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)
