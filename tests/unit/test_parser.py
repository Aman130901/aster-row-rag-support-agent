"""Unit tests for knowledge base parser and chunker."""

from app.config import settings
from app.models import DocumentStatus, PolicyAuthority
from app.retrieval.chunker import DocumentChunker
from app.retrieval.loader import DocumentLoader


def test_load_all_knowledge_base_files():
    """Verifies that all 14 markdown files in knowledge-base/ are parsed correctly."""
    loader = DocumentLoader(settings.KNOWLEDGE_BASE_DIR)
    docs = loader.load_all()
    assert len(docs) == 14

    doc_ids = {meta.document_id for _, meta, _ in docs}
    assert "RET-2026-01" in doc_ids
    assert "RET-2024-01" in doc_ids
    assert "MIG-TEST-04" in doc_ids


def test_superseded_and_draft_metadata():
    """Tests front matter flags for legacy and draft files."""
    loader = DocumentLoader(settings.KNOWLEDGE_BASE_DIR)
    legacy_file = settings.KNOWLEDGE_BASE_DIR / "02-returns-policy-legacy.md"
    draft_file = settings.KNOWLEDGE_BASE_DIR / "14-internal-content-migration-notes.md"

    legacy_meta, _ = loader.load_document(legacy_file)
    assert legacy_meta.status == DocumentStatus.SUPERSEDED
    assert legacy_meta.superseded_by == "RET-2026-01"

    draft_meta, _ = loader.load_document(draft_file)
    assert draft_meta.status == DocumentStatus.DRAFT
    assert draft_meta.policy_authority == PolicyAuthority.NONE
    assert draft_meta.customer_answering is False


def test_chunking_sections():
    """Tests that markdown is chunked into logical heading sections."""
    loader = DocumentLoader(settings.KNOWLEDGE_BASE_DIR)
    chunker = DocumentChunker()
    
    file_path = settings.KNOWLEDGE_BASE_DIR / "01-returns-policy-current.md"
    meta, body = loader.load_document(file_path)
    chunks = chunker.chunk_document(file_path.name, meta, body)

    assert len(chunks) >= 4
    headings = [c.heading for c in chunks]
    assert "Standard return window" in headings
    assert "Item condition" in headings
    assert "Return shipping and refunds" in headings
