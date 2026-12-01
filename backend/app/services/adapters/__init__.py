"""Multi-source CGM acquisition adapters normalizing all sources into UnifiedCGMRecord."""

from app.services.adapters.base import AdapterResult, CGMSourceAdapter
from app.services.adapters.nightscout_adapter import NightscoutAdapter
from app.services.adapters.public_dataset_adapter import PublicDatasetAdapter
from app.services.adapters.synthetic_adapter import SyntheticCGMAdapter

__all__ = [
    "AdapterResult",
    "CGMSourceAdapter",
    "PublicDatasetAdapter",
    "NightscoutAdapter",
    "SyntheticCGMAdapter",
]
