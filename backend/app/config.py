"""Application configuration using Pydantic Settings."""

from functools import lru_cache
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-driven application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "T2D CGM Explainable ML Backend"
    app_version: str = "1.0.0"
    environment: str = "development"
    debug: bool = True
    log_level: str = "INFO"

    # Server
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: str = "http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000"

    # Database
    database_url: str = Field(
        default="postgresql+psycopg2://postgres:postgres@localhost:5432/t2d_cgm_db"
    )
    db_echo: bool = False
    db_pool_size: int = 10
    db_max_overflow: int = 20

    # Nightscout REST API (configured via environment variables only)
    nightscout_base_url: str = ""
    nightscout_api_secret: str = ""
    nightscout_api_token: str = ""
    nightscout_timeout_seconds: float = 15.0
    nightscout_default_count: int = 288

    # CGM Preprocessing & Validation
    cgm_min_valid_mg_dl: float = 20.0
    cgm_max_valid_mg_dl: float = 600.0
    cgm_expected_interval_minutes: int = 5
    cgm_gap_threshold_minutes: int = 15

    # ML Feature Engineering, Artifacts & Prediction Thresholds
    model_artifacts_dir: str = "artifacts/models"
    evaluation_artifacts_dir: str = "artifacts/evaluation"
    ml_random_seed: int = 42
    risk_threshold_low: float = 0.30
    risk_threshold_high: float = 0.65
    cgm_min_coverage_pct_24h: float = 70.0
    cgm_min_coverage_pct_7d: float = 70.0

    # Explainable AI (SHAP & LIME)
    xai_artifacts_dir: str = "artifacts/xai"
    xai_shap_background_samples: int = 100
    lime_num_samples: int = 1000
    lime_num_features: int = 12

    @field_validator("nightscout_base_url")
    @classmethod
    def normalize_nightscout_url(cls, value: str) -> str:
        """Strip trailing slash from Nightscout URL."""
        return value.strip().rstrip("/") if value else ""

    @property
    def cors_origins_list(self) -> List[str]:
        """Parse comma-separated CORS origins into a list."""
        origins = [item.strip() for item in self.cors_origins.split(",") if item.strip()]
        return origins or ["*"]

    @property
    def is_sqlite(self) -> bool:
        """Return True if configured database URL uses SQLite."""
        return self.database_url.startswith("sqlite")


@lru_cache()
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
