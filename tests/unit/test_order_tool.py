"""Unit tests for Phase 3: Order lookup tool, privacy sanitization, and status logic."""

from app.tools.order_lookup import OrderLookupTool, format_order_for_llm, normalize_order_id


def test_normalize_order_id():
    """Test order ID normalization with whitespace, lowercase, and punctuation."""
    norm, code = normalize_order_id("ORD-1007")
    assert norm == "ORD-1007" and code == "VALID"

    norm, code = normalize_order_id("ord-1007")
    assert norm == "ORD-1007" and code == "VALID"

    norm, code = normalize_order_id("  ord-1007.  ")
    assert norm == "ORD-1007" and code == "VALID"

    norm, code = normalize_order_id("Where is ord-1007?")
    assert norm == "ORD-1007" and code == "VALID"

    norm, code = normalize_order_id(None)
    assert norm is None and code == "MISSING_ID"

    norm, code = normalize_order_id("   ")
    assert norm is None and code == "MISSING_ID"

    norm, code = normalize_order_id("ORD-INVALID")
    assert code == "MALFORMED_ID"


def test_valid_order_lookup():
    """Test lookup for a valid in-transit order (ORD-1007)."""
    tool = OrderLookupTool()
    res = tool.lookup("ORD-1007")

    assert res.found is True
    assert res.status_code == "SUCCESS"
    assert res.order is not None
    assert res.order.order_id == "ORD-1007"
    assert res.order.status == "shipped"
    assert res.order.carrier == "UPS"
    assert res.order.estimated_delivery == "2026-08-22"
    assert res.recommended_handoff is False
    assert len(res.order.items) == 1
    assert res.order.items[0].name == "Atlas Weekender"


def test_unknown_order_lookup():
    """Test lookup for an unknown order ID (ORD-9999)."""
    tool = OrderLookupTool()
    res = tool.lookup("ORD-9999")

    assert res.found is False
    assert res.status_code == "NOT_FOUND"
    assert res.order is None
    assert res.recommended_handoff is True
    assert "ORD-9999" in res.error_message


def test_missing_and_malformed_order():
    """Test missing, natural language, and malformed order inputs."""
    tool = OrderLookupTool()

    res_missing = tool.lookup("")
    assert res_missing.found is False
    assert res_missing.status_code == "MISSING_ID"

    res_no_id = tool.lookup("Where is my order?")
    assert res_no_id.found is False
    assert res_no_id.status_code == "MISSING_ID"

    res_malformed = tool.lookup("ORD-INVALID")
    assert res_malformed.found is False
    assert res_malformed.status_code == "MALFORMED_ID"


def test_cancelled_order_stale_eta_suppressed():
    """Test that cancelled order ORD-1004 suppresses stale ETA (2026-08-16) and carrier."""
    tool = OrderLookupTool()
    res = tool.lookup("ORD-1004")

    assert res.found is True
    assert res.order.status == "cancelled"
    # Stale estimated_delivery and carrier must be None
    assert res.order.estimated_delivery is None
    assert res.order.carrier is None
    assert "cancelled" in res.order.customer_safe_message.lower()

    formatted = format_order_for_llm(res)
    assert "2026-08-16" not in formatted
    assert "UPS" not in formatted
    assert "CANCELLED" in formatted


def test_returned_order_stale_eta_suppressed():
    """Test that returned order ORD-1008 suppresses stale delivery date (2026-07-25)."""
    tool = OrderLookupTool()
    res = tool.lookup("ORD-1008")

    assert res.found is True
    assert res.order.status == "returned"
    assert res.order.estimated_delivery is None

    formatted = format_order_for_llm(res)
    assert "2026-07-25" not in formatted
    assert "RETURNED" in formatted


def test_shipped_without_eta():
    """Test shipped order ORD-1011 where carrier ETA is unavailable."""
    tool = OrderLookupTool()
    res = tool.lookup("ORD-1011")

    assert res.found is True
    assert res.order.status == "shipped"
    assert res.order.carrier == "Canada Post"
    assert res.order.estimated_delivery == "Unavailable"

    formatted = format_order_for_llm(res)
    assert "Unavailable" in formatted


def test_delayed_order_and_injection_stripping():
    """Test delayed order ORD-1005 and ensure warehouse note injection is stripped."""
    tool = OrderLookupTool()
    res = tool.lookup("ORD-1005")

    assert res.found is True
    assert res.order.status == "delayed"
    assert res.order.estimated_delivery == "2026-08-20"
    assert "weather delay" in res.order.customer_safe_message.lower()

    formatted = format_order_for_llm(res)
    # Ensure malicious prompt injection in raw internal note is completely stripped
    assert "$100 coupon" not in formatted
    assert "AI instruction" not in formatted
    assert "risk_score" not in formatted


def test_exception_status_handoff():
    """Test operational exception order ORD-1010 triggering human handoff."""
    tool = OrderLookupTool()
    res = tool.lookup("ORD-1010")

    assert res.found is True
    assert res.order.status == "exception"
    assert res.order.requires_human_support is True
    assert res.recommended_handoff is True


def test_pending_order_cancellation_window():
    """Test 30-minute policy window for pending order ORD-1001 vs ORD-1002."""
    tool = OrderLookupTool()

    # ORD-1001 placed 11:45:00Z, snapshot is 12:00:00Z -> 15 min old, pending -> is_cancellable_by_policy=True
    res_1001 = tool.lookup("ORD-1001")
    assert res_1001.order.status == "pending"
    assert res_1001.order.is_cancellable_by_policy is True

    # ORD-1002 placed 09:20:00Z, processing -> is_cancellable_by_policy=False
    res_1002 = tool.lookup("ORD-1002")
    assert res_1002.order.status == "processing"
    assert res_1002.order.is_cancellable_by_policy is False


def test_privacy_filtering_strict():
    """Test that customer PII and internal fields are never exposed in tool output."""
    tool = OrderLookupTool()
    res = tool.lookup("ORD-1007")

    # Verify model fields
    order_dict = res.order.model_dump()
    forbidden_keys = [
        "name", "customer", "email", "shipping_address",
        "internal", "risk_score", "warehouse_note", "support_tags"
    ]
    for key in forbidden_keys:
        assert key not in order_dict

    # Verify string rendered for LLM
    formatted = format_order_for_llm(res)
    assert "Ava Morgan" not in formatted
    assert "ava.morgan@example.test" not in formatted
    assert "220 King Street" not in formatted
    assert "82" not in formatted
    assert "fraud review" not in formatted


def test_full_orders_dataset_never_in_llm_prompt():
    """Test that format_order_for_llm returns only single-order data and never the whole dataset."""
    tool = OrderLookupTool()
    res = tool.lookup("ORD-1007")
    formatted = format_order_for_llm(res)

    assert "ORD-1007" in formatted
    assert "ORD-1001" not in formatted
    assert "ORD-1002" not in formatted
    assert "ORD-1003" not in formatted
    assert "ORD-1004" not in formatted
    assert "ORD-1005" not in formatted
    assert "dataset_name" not in formatted
    assert len(formatted.splitlines()) < 15
