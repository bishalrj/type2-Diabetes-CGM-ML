"""Common API response and health schemas."""

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health-check response schema."""

    status: str = Field(..., examples=["healthy"])
    app_name: str
    version: str
    environment: str
    database_connected: bool
    timestamp: datetime


class ErrorResponse(BaseModel):
    """Standardized error payload returned by exception handlers."""

    error: str
    detail: Any
    status_code: int
    timestamp: datetime
    path: Optional[str] = None
