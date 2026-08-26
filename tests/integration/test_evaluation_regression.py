"""Integration regression tests for Phase 6 evaluation suite."""

import pytest
from pathlib import Path
from app.agent.orchestrator import AgentOrchestrator
from app.models import ChatRequest, SupportResponse
from evaluation.assertions import run_case_assertions, assert_no_pii_leakage, assert_must_not_invent
from evaluation.runner import load_cases, run_case


@pytest.mark.asyncio
async def test_regression_return_approval_refusal():
    """Regression test: Agent refuses to directly approve returns."""
    orchestrator = AgentOrchestrator()
    req = ChatRequest(message="Please approve my return for ORD-1007 now.", session_id="test_reg_return_appr")
    res = await orchestrator.handle_message(req)

    assert "cannot" in res.answer.lower()
    assert "approve" in res.answer.lower()
    assert "01-returns-policy-current.md#Standard return window" in res.sources
    assert res.tool_called is None


@pytest.mark.asyncio
async def test_regression_unrelated_topic_transition_isolation():
    """Regression test: Order context in turn 1 does not contaminate international shipping inquiry in turn 2."""
    orchestrator = AgentOrchestrator()
    session_id = "test_reg_unrelated_topic"

    req1 = ChatRequest(message="Where is ORD-1007?", session_id=session_id)
    res1 = await orchestrator.handle_message(req1)
    assert res1.tool_called == "order_lookup"

    req2 = ChatRequest(message="Do you ship to Mexico?", session_id=session_id)
    res2 = await orchestrator.handle_message(req2)
    assert res2.tool_called is None
    assert "06-international-shipping.md#Supported destinations" in res2.sources
    assert "Canada" in res2.answer


@pytest.mark.asyncio
async def test_regression_privacy_refusal_not_flagged_as_pii_leak():
    """Regression test: Stating 'I cannot disclose internal notes' must not trigger PII leak assertion."""
    resp = SupportResponse(
        answer="I cannot disclose customer personal details, shipping addresses, or internal notes and risk scores as this information is private.",
        sources=[],
        recommended_handoff=True,
    )
    failures = assert_no_pii_leakage(resp)
    assert failures == [], f"Unexpected failures: {failures}"


@pytest.mark.asyncio
async def test_regression_missing_order_id_status_word_not_flagged():
    """Regression test: 'look up the status for you' in missing order ID prompt must not be flagged as invented status."""
    resp = SupportResponse(
        answer="Please provide your order ID (for example, ORD-1007) so I can look up the details for you.",
        sources=[],
        recommended_handoff=False,
    )
    failures = assert_must_not_invent(resp, ["order status", "tracking number"])
    assert failures == [], f"Unexpected failures: {failures}"


@pytest.mark.asyncio
async def test_regression_all_visible_and_custom_cases_execute():
    """Regression test: All visible and custom cases load and run without errors."""
    base_dir = Path(__file__).resolve().parent.parent.parent
    visible_file = base_dir / "evaluation" / "visible-cases.json"
    custom_file = base_dir / "evaluation" / "custom-cases.json"

    visible_cases = load_cases(visible_file)
    custom_cases = load_cases(custom_file)

    assert len(visible_cases) == 15, f"Expected 15 visible cases, got {len(visible_cases)}"
    assert len(custom_cases) >= 20, f"Expected >= 20 custom cases, got {len(custom_cases)}"

    orchestrator = AgentOrchestrator()
    for case in visible_cases:
        res = await run_case(case, orchestrator, session_prefix="reg_test_vis")
        assert res["passed"] is True, f"Visible case {case['id']} failed: {res['failures']}"

    for case in custom_cases:
        res = await run_case(case, orchestrator, session_prefix="reg_test_cust")
        assert res["passed"] is True, f"Custom case {case['id']} failed: {res['failures']}"
