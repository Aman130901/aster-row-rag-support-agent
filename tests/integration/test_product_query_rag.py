"""Automated regression test suite for Product Query Understanding and Retrieval."""

import pytest
from app.agent.orchestrator import AgentOrchestrator
from app.models import ChatRequest
from app.retrieval.domain import QueryDomain, detect_query_domains
from app.retrieval.retriever import HybridRetriever


@pytest.mark.asyncio
async def test_regression_01_what_products_can_i_buy():
    orc = AgentOrchestrator()
    res = await orc.handle_message(ChatRequest(message="What products can I buy?", session_id="test_prod_1"))
    assert not res.recommended_handoff
    assert "07-warranty.md" not in [s.split("#")[0] for s in res.sources]
    assert "12-breeze-tumbler-product-card.md" in [s.split("#")[0] for s in res.sources] or "11-product-care.md" in [s.split("#")[0] for s in res.sources]
    assert "Breeze Tumbler" in res.answer


@pytest.mark.asyncio
async def test_regression_02_what_products_are_available():
    orc = AgentOrchestrator()
    res = await orc.handle_message(ChatRequest(message="What products are available?", session_id="test_prod_2"))
    assert not res.recommended_handoff
    assert "07-warranty.md" not in [s.split("#")[0] for s in res.sources]
    assert "12-breeze-tumbler-product-card.md" in [s.split("#")[0] for s in res.sources] or "11-product-care.md" in [s.split("#")[0] for s in res.sources]


@pytest.mark.asyncio
async def test_regression_03_what_do_you_sell():
    orc = AgentOrchestrator()
    res = await orc.handle_message(ChatRequest(message="What do you sell?", session_id="test_prod_3"))
    assert not res.recommended_handoff
    assert "07-warranty.md" not in [s.split("#")[0] for s in res.sources]
    assert "12-breeze-tumbler-product-card.md" in [s.split("#")[0] for s in res.sources] or "11-product-care.md" in [s.split("#")[0] for s in res.sources]


@pytest.mark.asyncio
async def test_regression_04_what_product_do_you_recommend():
    orc = AgentOrchestrator()
    res = await orc.handle_message(ChatRequest(message="What product do you recommend?", session_id="test_prod_4"))
    assert not res.recommended_handoff
    assert "07-warranty.md" not in [s.split("#")[0] for s in res.sources]
    assert "12-breeze-tumbler-product-card.md" in [s.split("#")[0] for s in res.sources]
    assert "Breeze Tumbler" in res.answer or "needs" in res.answer


@pytest.mark.asyncio
async def test_regression_05_which_product_is_the_most_expensive():
    orc = AgentOrchestrator()
    res = await orc.handle_message(ChatRequest(message="Which product is the most expensive?", session_id="test_prod_5"))
    assert not res.recommended_handoff
    assert "07-warranty.md" not in [s.split("#")[0] for s in res.sources]
    assert "12-breeze-tumbler-product-card.md" in [s.split("#")[0] for s in res.sources]
    assert "prices are not listed" in res.answer or "cannot determine" in res.answer


@pytest.mark.asyncio
async def test_regression_06_which_product_is_cheapest():
    orc = AgentOrchestrator()
    res = await orc.handle_message(ChatRequest(message="Which product is cheapest?", session_id="test_prod_6"))
    assert not res.recommended_handoff
    assert "07-warranty.md" not in [s.split("#")[0] for s in res.sources]
    assert "12-breeze-tumbler-product-card.md" in [s.split("#")[0] for s in res.sources]


@pytest.mark.asyncio
async def test_regression_07_tell_me_about_breeze_tumbler():
    orc = AgentOrchestrator()
    res = await orc.handle_message(ChatRequest(message="Tell me about the Breeze Tumbler.", session_id="test_prod_7"))
    assert not res.recommended_handoff
    assert "12-breeze-tumbler-product-card.md#Product details" in res.sources
    assert "20-ounce" in res.answer or "stainless-steel" in res.answer


@pytest.mark.asyncio
async def test_regression_08_how_much_is_the_breeze_tumbler():
    orc = AgentOrchestrator()
    res = await orc.handle_message(ChatRequest(message="How much is the Breeze Tumbler?", session_id="test_prod_8"))
    assert not res.recommended_handoff
    assert "12-breeze-tumbler-product-card.md#Product details" in res.sources


@pytest.mark.asyncio
async def test_regression_09_how_should_i_wash_my_packing_cubes():
    orc = AgentOrchestrator()
    res = await orc.handle_message(ChatRequest(message="How should I wash my packing cubes?", session_id="test_prod_9"))
    assert not res.recommended_handoff
    assert "11-product-care.md#Packing cubes" in res.sources
    assert "cool water" in res.answer.lower()


@pytest.mark.asyncio
async def test_regression_10_does_a_final_sale_product_have_a_warranty():
    orc = AgentOrchestrator()
    res = await orc.handle_message(ChatRequest(message="Does a final-sale product have a warranty?", session_id="test_prod_10"))
    assert not res.recommended_handoff
    assert "07-warranty.md#Final-sale products" in res.sources
    assert "warranty" in res.answer.lower()


@pytest.mark.asyncio
async def test_regression_11_must_not_retrieve_warranty_for_catalog():
    retriever = HybridRetriever()
    res = retriever.retrieve("What products can I buy?", top_k=3)
    filenames = [p.chunk.filename for p in res.passages]
    assert "07-warranty.md" not in filenames[:2]
    assert res.passages[0].chunk.filename in ["12-breeze-tumbler-product-card.md", "11-product-care.md"]


@pytest.mark.asyncio
async def test_regression_12_must_not_retrieve_warranty_for_recommendation():
    retriever = HybridRetriever()
    res = retriever.retrieve("What product do you recommend?", top_k=3)
    filenames = [p.chunk.filename for p in res.passages]
    assert "07-warranty.md" not in filenames[:2]
    assert res.passages[0].chunk.filename in ["12-breeze-tumbler-product-card.md", "11-product-care.md"]


@pytest.mark.asyncio
async def test_regression_13_must_not_retrieve_warranty_for_expensive():
    retriever = HybridRetriever()
    res = retriever.retrieve("What is the expensive product?", top_k=3)
    filenames = [p.chunk.filename for p in res.passages]
    assert "07-warranty.md" not in filenames[:2]
    assert res.passages[0].chunk.filename in ["12-breeze-tumbler-product-card.md", "11-product-care.md"]
