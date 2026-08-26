"""Integration tests verifying the customer-facing interface flows and API independence."""

import pytest
from httpx import AsyncClient, ASGITransport
from app.api import app
from app.agent.orchestrator import AgentOrchestrator
from app.models import ChatRequest, SupportResponse


@pytest.mark.asyncio
async def test_fastapi_layer_independent_execution():
    """Verifies that FastAPI /chat and /health endpoints work independently."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Health check
        health_resp = await client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert "Aster & Row" in health_data["app_name"]

        # 2. Knowledge question via API
        chat_resp = await client.post("/chat", json={"message": "What is the standard return window?"})
        assert chat_resp.status_code == 200
        chat_data = chat_resp.json()
        assert "30 calendar days" in chat_data["answer"]
        assert "01-returns-policy-current.md#Standard return window" in chat_data["sources"]
        assert chat_data["recommended_handoff"] is False


@pytest.mark.asyncio
async def test_ui_flow_1_knowledge_base_question():
    """UI Verification 1: Knowledge-base question returns answer with sources."""
    orchestrator = AgentOrchestrator()
    req = ChatRequest(message="What is the standard return window for bags?", session_id="ui_test_kb")
    res: SupportResponse = await orchestrator.handle_message(req)

    assert "30 calendar days" in res.answer
    assert "01-returns-policy-current.md#Standard return window" in res.sources
    assert res.tool_called is None
    assert res.recommended_handoff is False


@pytest.mark.asyncio
async def test_ui_flow_2_order_lookup():
    """UI Verification 2: Order lookup displays status, carrier, tracking, and eta."""
    orchestrator = AgentOrchestrator()
    req = ChatRequest(message="Where is ORD-1007 and when will it arrive?", session_id="ui_test_order")
    res: SupportResponse = await orchestrator.handle_message(req)

    assert "ORD-1007" in res.answer
    assert "UPS" in res.answer
    assert "August 22, 2026" in res.answer
    assert res.tool_called == "order_lookup"
    assert res.tool_arguments == {"order_id": "ORD-1007"}
    assert res.recommended_handoff is False


@pytest.mark.asyncio
async def test_ui_flow_3_multi_turn_question():
    """UI Verification 3: Multi-turn contextual follow-up resolves referent correctly."""
    orchestrator = AgentOrchestrator()
    session_id = "ui_test_multiturn"

    # Turn 1: International shipping question
    req1 = ChatRequest(message="Do you ship internationally?", session_id=session_id)
    res1: SupportResponse = await orchestrator.handle_message(req1)
    assert "Canada" in res1.answer

    # Turn 2: Follow-up question "What about Canada?"
    req2 = ChatRequest(message="What about Canada?", session_id=session_id)
    res2: SupportResponse = await orchestrator.handle_message(req2)
    assert "5–9 business days" in res2.answer
    assert "06-international-shipping.md#Canada delivery estimate" in res2.sources


@pytest.mark.asyncio
async def test_ui_flow_4_refusal_and_abstention():
    """UI Verification 4: Correct refusal/abstention on unanswerable question."""
    orchestrator = AgentOrchestrator()
    req = ChatRequest(message="Are your products vegan certified?", session_id="ui_test_abstention")
    res: SupportResponse = await orchestrator.handle_message(req)

    assert "does not contain sufficient information" in res.answer
    assert res.recommended_handoff is True
    assert res.handoff_reason == "insufficient_evidence"


@pytest.mark.asyncio
async def test_ui_flow_5_human_handoff():
    """UI Verification 5: Human handoff recommended for damaged final sale item review."""
    orchestrator = AgentOrchestrator()
    req = ChatRequest(message="My final-sale bag arrived with a broken zipper yesterday.", session_id="ui_test_handoff")
    res: SupportResponse = await orchestrator.handle_message(req)

    assert "7 calendar days" in res.answer
    assert "human" in res.answer.lower()
    assert res.recommended_handoff is True
    assert res.handoff_reason == "damaged_item_claim_review"
    assert "03-final-sale-and-promotions.md#Damaged or incorrect items" in res.sources
