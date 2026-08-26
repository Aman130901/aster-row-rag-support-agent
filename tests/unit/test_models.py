"""Unit tests for Pydantic models."""

from app.models import (
    CustomerSafeItem,
    CustomerSafeOrder,
    DocumentChunk,
    DocumentMetadata,
    DocumentStatus,
    OrderLookupResult,
    PolicyAuthority,
    SupportResponse,
)


def test_document_metadata_and_chunk():
    """Tests document metadata and chunk citation formatting."""
    meta = DocumentMetadata(
        document_id="RET-2026-01",
        title="Returns Policy",
        status=DocumentStatus.ACTIVE,
        policy_authority=PolicyAuthority.OFFICIAL,
    )
    chunk = DocumentChunk(
        chunk_id="RET-2026-01-0",
        document_id="RET-2026-01",
        filename="01-returns-policy-current.md",
        title="Returns Policy",
        heading="Standard return window",
        content="30 calendar days of delivery.",
        metadata=meta,
    )
    assert chunk.citation == "01-returns-policy-current.md#Standard return window"


def test_customer_safe_order_no_pii():
    """Tests that CustomerSafeOrder does not accept or leak customer PII fields."""
    order = CustomerSafeOrder(
        order_id="ORD-1007",
        membership_tier="standard",
        items=[CustomerSafeItem(name="Atlas Weekender", quantity=1)],
        placed_at="2026-08-11T15:05:00Z",
        status="shipped",
        status_updated_at="2026-08-14T20:40:00Z",
        carrier="UPS",
        tracking_number="1ZAR100700000007",
        estimated_delivery="2026-08-22",
    )
    order_dict = order.model_dump()
    assert "email" not in order_dict
    assert "shipping_address" not in order_dict
    assert "risk_score" not in order_dict
    assert "warehouse_note" not in order_dict


def test_support_response_model():
    """Tests SupportResponse schema."""
    res = SupportResponse(
        answer="You have 30 calendar days to return an item.",
        sources=["01-returns-policy-current.md#Standard return window"],
        recommended_handoff=False,
    )
    assert len(res.sources) == 1
    assert not res.recommended_handoff
