"""Structured logging and observability utilities with strict PII/internal redaction."""

import json
import logging
import re
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Set
from app.config import settings
from app.models import TraceRecord

# Explicit sets of sensitive and internal keys for redaction
_SENSITIVE_KEYS: Set[str] = {
    "api_key",
    "secret",
    "password",
    "token",
    "auth",
    "authorization",
    "credentials",
    "bearer",
    "gemini_api_key",
    "email",
    "customer_email",
    "address",
    "customer_address",
    "shipping_address",
    "street",
    "phone",
}

_INTERNAL_KEYS: Set[str] = {
    "risk_score",
    "warehouse_note",
    "support_tags",
    "internal_notes",
    "internal_note",
}


def sanitize_text_for_logging(text: str) -> str:
    """Sanitizes PII and credentials from string values."""
    if not isinstance(text, str):
        return text
    # 1. Redact email addresses
    text = re.sub(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", "[REDACTED_EMAIL]", text)
    # 2. Redact API key tokens (e.g. Google/Gemini API keys AIzaSy...)
    text = re.sub(r"AIza[0-9A-Za-z-_]{25,50}", "[REDACTED_API_KEY]", text)
    # 3. Redact street addresses
    text = re.sub(
        r"\b\d+\s+[A-Za-z0-9\s,]+(Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr)\b",
        "[REDACTED_ADDRESS]",
        text,
        flags=re.IGNORECASE,
    )
    return text


def sanitize_for_logging(data: Any) -> Any:
    """Recursively sanitizes sensitive PII, credentials, and internal fields before logging."""
    if isinstance(data, dict):
        sanitized = {}
        for k, v in data.items():
            key_lower = str(k).lower()
            if key_lower in _SENSITIVE_KEYS:
                sanitized[k] = "[REDACTED]"
            elif key_lower in _INTERNAL_KEYS:
                sanitized[k] = "[REDACTED_INTERNAL]"
            else:
                sanitized[k] = sanitize_for_logging(v)
        return sanitized
    elif isinstance(data, list):
        return [sanitize_for_logging(item) for item in data]
    elif isinstance(data, str):
        return sanitize_text_for_logging(data)
    return data


class JsonFormatter(logging.Formatter):
    """Formats log records as structured JSON lines."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": sanitize_text_for_logging(record.getMessage()),
        }
        if hasattr(record, "trace_id"):
            log_entry["trace_id"] = record.trace_id
        if hasattr(record, "session_id"):
            log_entry["session_id"] = record.session_id
        if hasattr(record, "trace_data"):
            log_entry["trace"] = record.trace_data
        elif hasattr(record, "extra_data"):
            log_entry["data"] = record.extra_data
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_entry, default=str)


def setup_logger(name: str = "aster_row", debug: Optional[bool] = None) -> logging.Logger:
    """Configures and returns the application logger with JSON output."""
    app_logger = logging.getLogger(name)

    is_debug = debug if debug is not None else (settings.DEBUG or settings.LOG_LEVEL.upper() == "DEBUG")
    level = logging.DEBUG if is_debug else getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)
    app_logger.setLevel(level)

    if not app_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        app_logger.addHandler(handler)
        app_logger.propagate = False

    return app_logger


def set_debug_mode(enabled: bool = True) -> None:
    """Enables or disables debug-level logging dynamically."""
    settings.DEBUG = enabled
    logger.setLevel(logging.DEBUG if enabled else logging.INFO)


logger = setup_logger()


def log_trace(trace: TraceRecord) -> None:
    """Logs a structured, fully sanitized trace record for an agent turn."""
    trace_dict = trace.model_dump(mode="json")
    sanitized_trace = sanitize_for_logging(trace_dict)

    logger.info(
        f"Completed agent turn for session {trace.session_id}",
        extra={
            "trace_id": trace.trace_id,
            "session_id": trace.session_id,
            "trace_data": sanitized_trace,
            "extra_data": sanitized_trace,
        },
    )
