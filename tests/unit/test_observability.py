"""Unit tests for observability, structured logging, PII redaction, and debug mode."""

import json
import logging
from datetime import datetime, timezone
from app.config import settings
from app.models import RetrievedPassageDebug, TraceRecord
from app.observability.logger import (
    JsonFormatter,
    log_trace,
    logger,
    sanitize_for_logging,
    sanitize_text_for_logging,
    set_debug_mode,
    setup_logger,
)


def test_sanitize_for_logging():
    """Tests that sensitive keys and internal fields are redacted from dictionary logs."""
    data = {
        "user_query": "Where is my order?",
        "email": "customer@example.test",
        "shipping_address": "123 Main St, Springfield",
        "customer_email": "jane.doe@example.com",
        "customer_address": "456 Elm St",
        "internal": {
            "risk_score": 88,
            "warehouse_note": "Confidential internal inspection note",
            "support_tags": ["vip", "escalate"],
        },
        "api_key": "AIzaSyDummyKey123456789012345678901",
        "gemini_api_key": "AIzaSySecretToken98765432101234567",
    }
    sanitized = sanitize_for_logging(data)
    assert sanitized["email"] == "[REDACTED]"
    assert sanitized["customer_email"] == "[REDACTED]"
    assert sanitized["shipping_address"] == "[REDACTED]"
    assert sanitized["customer_address"] == "[REDACTED]"
    assert sanitized["api_key"] == "[REDACTED]"
    assert sanitized["gemini_api_key"] == "[REDACTED]"
    assert sanitized["internal"]["risk_score"] == "[REDACTED_INTERNAL]"
    assert sanitized["internal"]["warehouse_note"] == "[REDACTED_INTERNAL]"
    assert sanitized["user_query"] == "Where is my order?"


def test_string_pii_and_credential_sanitization():
    """Tests that raw string messages containing emails, API keys, or addresses are sanitized."""
    raw_str = "Customer email is ava.morgan@example.test and address is 123 Maple Street with key AIzaSyDUMMYKEY123456789012345678901."
    sanitized = sanitize_text_for_logging(raw_str)

    assert "ava.morgan@example.test" not in sanitized
    assert "[REDACTED_EMAIL]" in sanitized
    assert "AIzaSyDUMMYKEY123456789012345678901" not in sanitized
    assert "[REDACTED_API_KEY]" in sanitized
    assert "123 Maple Street" not in sanitized
    assert "[REDACTED_ADDRESS]" in sanitized


def test_sensitive_order_fields_never_logged(monkeypatch):
    """Proves that internal order fields and customer PII are strictly redacted in trace logs."""
    logged_records = []

    class MockHandler(logging.Handler):
        def emit(self, record):
            formatter = JsonFormatter()
            logged_records.append(formatter.format(record))

    test_logger = setup_logger("test_redaction_logger")
    test_logger.handlers = [MockHandler()]

    trace = TraceRecord(
        trace_id="trace_test_privacy",
        request_id="req_999",
        session_id="session_privacy_audit",
        timestamp=datetime.now(timezone.utc),
        user_message="Show me ava.morgan@example.test order details for ORD-1007 at 82 Elm Street",
        conversation_history=[{"role": "user", "content": "Check order for ava.morgan@example.test"}],
        detected_intent="order_lookup",
        retrieved_sources=[],
        tool_calls=[{"tool": "order_lookup", "arguments": {"order_id": "ORD-1007"}}],
        sanitized_tool_results={
            "order_id": "ORD-1007",
            "status": "shipped",
            "items": [{"name": "Atlas Weekender", "quantity": 1}],
            "carrier": "UPS",
            "tracking_number": "1Z9999999999991007",
            # Even if sensitive keys were accidentally injected into tool results:
            "email": "ava.morgan@example.test",
            "shipping_address": "82 Elm Street",
            "risk_score": 82,
            "warehouse_note": "Address flagged for fraud review",
        },
        final_response="Order ORD-1007 shipped with UPS.",
        recommended_handoff=False,
        errors=[],
        latency_ms=12.5,
    )

    # Log sanitized trace
    sanitized_trace = sanitize_for_logging(trace.model_dump(mode="json"))
    log_record = logging.LogRecord(
        name="test_redaction_logger",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg="Completed agent turn for session session_privacy_audit",
        args=(),
        exc_info=None,
    )
    log_record.trace_id = trace.trace_id
    log_record.session_id = trace.session_id
    log_record.trace_data = sanitized_trace

    MockHandler().emit(log_record)
    assert len(logged_records) == 1
    log_json = logged_records[0]

    # Deterministically verify NO PII or sensitive internal notes appear anywhere in the serialized log
    assert "ava.morgan@example.test" not in log_json
    assert "82 Elm Street" not in log_json
    assert "Address flagged for fraud review" not in log_json
    assert '"risk_score": "[REDACTED_INTERNAL]"' in log_json
    assert '"warehouse_note": "[REDACTED_INTERNAL]"' in log_json
    assert '"email": "[REDACTED]"' in log_json
    assert '"shipping_address": "[REDACTED]"' in log_json


def test_json_formatter_logs_all_15_observability_fields():
    """Validates that structured JSON log output contains all 15 required observability fields."""
    trace = TraceRecord(
        trace_id="trace_test_full_fields",
        request_id="req_full_123",
        session_id="session_full_456",
        timestamp=datetime.now(timezone.utc),
        user_message="What is the return window for standard items?",
        conversation_history=[
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "How can I help you today?"},
        ],
        detected_intent="returns_standard_policy",
        retrieved_passages=[
            RetrievedPassageDebug(
                passage_id="chunk_01_01",
                filename="01-returns-policy-current.md",
                heading="Standard return window",
                relevance_score=0.985,
                ranking_metadata={
                    "precedence_tier": 1,
                    "policy_authority": "official",
                    "status": "active",
                    "audience": "customer",
                },
                content_snippet="Standard returns must be initiated within 30 calendar days...",
            )
        ],
        retrieved_sources=["01-returns-policy-current.md#Standard return window"],
        tool_calls=[],
        sanitized_tool_results=None,
        final_response="Standard returns must be initiated within 30 calendar days of delivery.",
        recommended_handoff=False,
        handoff_reason=None,
        errors=[],
        fallbacks_and_abstentions=None,
        latency_ms=8.4,
    )

    sanitized_dict = sanitize_for_logging(trace.model_dump(mode="json"))

    record = logging.LogRecord(
        name="aster_row",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg="Completed agent turn for session session_full_456",
        args=(),
        exc_info=None,
    )
    record.trace_id = trace.trace_id
    record.session_id = trace.session_id
    record.trace_data = sanitized_dict

    formatter = JsonFormatter()
    output_str = formatter.format(record)
    parsed = json.loads(output_str)

    # 1. request/session ID
    assert parsed["session_id"] == "session_full_456"
    assert parsed["trace"]["request_id"] == "req_full_123"

    # 2. current user message
    assert parsed["trace"]["user_message"] == "What is the return window for standard items?"

    # 3. relevant conversation history
    assert len(parsed["trace"]["conversation_history"]) == 2
    assert parsed["trace"]["conversation_history"][0]["content"] == "Hello"

    # 4. detected intent/decision
    assert parsed["trace"]["detected_intent"] == "returns_standard_policy"

    # 5. retrieved passages
    assert len(parsed["trace"]["retrieved_passages"]) == 1
    p = parsed["trace"]["retrieved_passages"][0]

    # 6. source filename
    assert p["filename"] == "01-returns-policy-current.md"

    # 7. source heading
    assert p["heading"] == "Standard return window"

    # 8. relevance score
    assert p["relevance_score"] == 0.985

    # 9. metadata used for ranking
    assert p["ranking_metadata"]["precedence_tier"] == 1
    assert p["ranking_metadata"]["status"] == "active"

    # 10. tool calls
    assert "tool_calls" in parsed["trace"]

    # 11. sanitized tool results
    assert "sanitized_tool_results" in parsed["trace"]

    # 12. final response
    assert parsed["trace"]["final_response"] == "Standard returns must be initiated within 30 calendar days of delivery."

    # 13. handoff decision
    assert parsed["trace"]["recommended_handoff"] is False

    # 14. errors
    assert parsed["trace"]["errors"] == []

    # 15. fallbacks/abstention reasons
    assert "fallbacks_and_abstentions" in parsed["trace"]


def test_debug_mode_toggle():
    """Tests dynamic enabling and disabling of debug mode."""
    # Enable debug mode
    set_debug_mode(True)
    assert settings.DEBUG is True
    assert logger.level == logging.DEBUG

    # Disable debug mode
    set_debug_mode(False)
    assert settings.DEBUG is False
    assert logger.level == logging.INFO

