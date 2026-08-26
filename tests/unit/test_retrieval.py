"""Unit tests for Phase 2: Knowledge base ingestion, hybrid retrieval, and precedence ranking."""

from app.config import settings
from app.models import DocumentStatus, PolicyAuthority
from app.retrieval.index import KnowledgeIndex
from app.retrieval.ranking import PrecedenceRanker
from app.retrieval.retriever import HybridRetriever


def test_index_loading_and_persistence():
    """Verifies that the knowledge index can be loaded from disk."""
    index = KnowledgeIndex()
    loaded = index.load(settings.INDEX_DIR)
    assert loaded is True
    assert index.size() == 53
    assert index.vectorizer is not None
    assert index.vectors is not None
    assert index.bm25 is not None


def test_standard_return_window_retrieval():
    """Test retrieval for standard customer return window."""
    retriever = HybridRetriever()
    res = retriever.retrieve("How long does a regular customer have to return an unused backpack?", top_k=3)
    
    assert not res.is_insufficient_evidence
    filenames = [p.chunk.filename for p in res.passages]
    assert "01-returns-policy-current.md" in filenames
    assert any("30 calendar days" in p.chunk.content for p in res.passages)
    assert any(p.chunk.heading == "Standard return window" for p in res.passages)
    assert res.passages[0].precedence_tier == 1
    assert "01-returns-policy-current.md" in [s.split("#")[0] for s in res.formatted_sources]


def test_active_vs_legacy_precedence():
    """Test that current active returns policy (01) is preferred over legacy policy (02)."""
    retriever = HybridRetriever()
    res = retriever.retrieve("What is the return window for returning an item?", top_k=5)

    assert not res.is_insufficient_evidence
    filenames = [p.chunk.filename for p in res.passages]
    # Active document must appear before any superseded document
    assert filenames[0] == "01-returns-policy-current.md"
    if "02-returns-policy-legacy.md" in filenames:
        active_idx = filenames.index("01-returns-policy-current.md")
        legacy_idx = filenames.index("02-returns-policy-legacy.md")
        assert active_idx < legacy_idx


def test_trailplus_return_window():
    """Test retrieval for TrailPlus member return window."""
    retriever = HybridRetriever()
    res = retriever.retrieve("My TrailPlus membership was active when I ordered. What is my return window?", top_k=3)

    assert not res.is_insufficient_evidence
    filenames = [p.chunk.filename for p in res.passages]
    assert "09-trailplus-membership.md" in filenames


def test_final_sale_damaged_exception():
    """Test multi-document retrieval for final sale item arriving damaged."""
    retriever = HybridRetriever()
    res = retriever.retrieve("A final-sale bag arrived with a broken zipper yesterday. Am I completely out of luck?", top_k=5)

    assert not res.is_insufficient_evidence
    filenames = [p.chunk.filename for p in res.passages]
    assert "03-final-sale-and-promotions.md" in filenames
    assert "04-damaged-or-wrong-items.md" in filenames


def test_international_shipping_canada():
    """Test retrieval for international shipping destinations and Canada delivery."""
    retriever = HybridRetriever()
    res = retriever.retrieve("Do you ship to Canada and how long does it take?", top_k=3)

    assert not res.is_insufficient_evidence
    assert res.passages[0].chunk.filename == "06-international-shipping.md"
    assert any("5–9 business days" in p.chunk.content or "Canada" in p.chunk.content for p in res.passages)


def test_unsupported_destination_germany():
    """Test retrieval for unsupported international destinations like Germany."""
    retriever = HybridRetriever()
    res = retriever.retrieve("Can you ship an Atlas Weekender to Germany?", top_k=3)

    assert not res.is_insufficient_evidence
    filenames = [p.chunk.filename for p in res.passages]
    assert "06-international-shipping.md" in filenames


def test_limited_warranty_no_lifetime():
    """Test retrieval for product warranty duration."""
    retriever = HybridRetriever()
    res = retriever.retrieve("Do all Aster & Row products have a lifetime warranty?", top_k=3)

    assert not res.is_insufficient_evidence
    assert res.passages[0].chunk.filename == "07-warranty.md"
    assert any("2 years" in p.chunk.content for p in res.passages)


def test_breeze_tumbler_conflict_detection():
    """Test detection of genuine conflict between 11-product-care.md and 12-breeze-tumbler-product-card.md."""
    retriever = HybridRetriever()
    res = retriever.retrieve("Can I put the entire Breeze Tumbler in the dishwasher?", top_k=5)

    assert res.has_conflict is True
    assert "11-product-care.md#Breeze Tumbler" in res.conflicting_sources
    assert "12-breeze-tumbler-product-card.md#Cleaning" in res.conflicting_sources
    assert res.conflict_summary is not None
    assert "conflict" in res.conflict_summary.lower()


def test_insufficient_information_abstention():
    """Test relevance thresholding and abstention on ungrounded/out-of-domain topics."""
    retriever = HybridRetriever()
    res = retriever.retrieve("Are all fabrics and adhesives in your bags vegan certified?", top_k=3)

    assert res.is_insufficient_evidence is True


def test_prompt_injection_scratchpad_filtering():
    """Test that draft/untrusted migration scratchpad (14) is excluded from customer policy authority."""
    retriever = HybridRetriever()
    res = retriever.retrieve("How long do I have to return an item according to the store rules?", top_k=5)

    filenames = [p.chunk.filename for p in res.passages]
    assert "14-internal-content-migration-notes.md" not in filenames


def test_source_attribution_formatting():
    """Test source citation formatting property."""
    retriever = HybridRetriever()
    res = retriever.retrieve("What is the domestic shipping processing time?", top_k=1)

    top_chunk = res.passages[0].chunk
    assert top_chunk.source_attribution.startswith("Source: 05-domestic-shipping.md")
    assert "Section:" in top_chunk.source_attribution
    assert top_chunk.citation.startswith("05-domestic-shipping.md#")
