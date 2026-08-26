"""Unit tests for application configuration."""

from datetime import datetime, timezone
from pathlib import Path
from app.config import settings


def test_default_config():
    """Verifies default settings are configured properly."""
    assert settings.APP_NAME == "Aster & Row Support Agent"
    assert settings.APP_ENV in ("development", "test", "production")
    assert isinstance(settings.SNAPSHOT_AT, datetime)
    assert settings.SNAPSHOT_AT.tzinfo is not None
    assert settings.KNOWLEDGE_BASE_DIR.exists()
    assert settings.DATA_DIR.exists()
    assert settings.ORDERS_FILE.exists()


def test_snapshot_timestamp():
    """Verifies snapshot timestamp matches 2026-08-15T12:00:00Z."""
    assert settings.SNAPSHOT_AT.year == 2026
    assert settings.SNAPSHOT_AT.month == 8
    assert settings.SNAPSHOT_AT.day == 15
    assert settings.SNAPSHOT_AT.hour == 12
