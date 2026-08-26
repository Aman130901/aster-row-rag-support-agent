"""Application configuration settings using Pydantic Settings."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Base directory of the repository
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application configuration settings."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App Info
    APP_NAME: str = "Aster & Row Support Agent"
    APP_ENV: str = "development"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # Operational snapshot reference time (from orders.json)
    SNAPSHOT_AT: datetime = Field(
        default_factory=lambda: datetime(2026, 8, 15, 12, 0, 0, tzinfo=timezone.utc)
    )

    # LLM Settings
    GEMINI_API_KEY: Optional[str] = None
    LLM_MODEL: str = "gemini-2.5-flash"
    LLM_TEMPERATURE: float = 0.0

    # Retrieval & Paths
    KNOWLEDGE_BASE_DIR: Path = Field(default_factory=lambda: BASE_DIR / "knowledge-base")
    DATA_DIR: Path = Field(default_factory=lambda: BASE_DIR / "data")
    ORDERS_FILE: Path = Field(default_factory=lambda: BASE_DIR / "data" / "orders.json")
    INDEX_DIR: Path = Field(default_factory=lambda: BASE_DIR / "data" / "index")


# Global singleton settings instance
settings = Settings()
