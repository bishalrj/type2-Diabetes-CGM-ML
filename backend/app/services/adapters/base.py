"""Base interface and result container for CGM acquisition adapters."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from app.schemas.sources import SourceType, UnifiedCGMRecord


@dataclass
class AdapterResult:
    """Normalized records and provenance metadata returned by an acquisition adapter."""

    source_type: SourceType
    dataset_id: str
    is_synthetic: bool
    records: list[UnifiedCGMRecord]
    provenance: dict[str, Any]


class CGMSourceAdapter(ABC):
    """Abstract base class for independent CGM data acquisition sources."""

    source_type: SourceType

    @abstractmethod
    def to_unified_dict_list(self, result: AdapterResult) -> list[dict[str, Any]]:
        """Convert UnifiedCGMRecord list to preprocessing-ready dictionaries."""
