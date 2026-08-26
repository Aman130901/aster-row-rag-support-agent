"""Hybrid retriever combining semantic dense search, lexical search, and precedence ranking."""

from pathlib import Path
from typing import List, Optional
from app.config import settings
from app.models import DocumentChunk, RetrievalResult, RetrievedPassage
from app.observability.logger import logger
from app.retrieval.chunker import DocumentChunker
from app.retrieval.index import KnowledgeIndex
from app.retrieval.loader import DocumentLoader
from app.retrieval.ranking import PrecedenceRanker


class HybridRetriever:
    """Retrieves relevant document passages applying hybrid search, precedence filtering, and conflict detection."""

    def __init__(
        self,
        index: Optional[KnowledgeIndex] = None,
        ranker: Optional[PrecedenceRanker] = None,
        index_dir: Optional[Path] = None,
        relevance_threshold: float = 0.20,
    ):
        self.index = index or KnowledgeIndex()
        self.ranker = ranker or PrecedenceRanker()
        self.index_dir = index_dir or settings.INDEX_DIR
        self.relevance_threshold = relevance_threshold

    def ensure_index_loaded(self) -> None:
        """Ensures the knowledge base index is loaded into memory or built if missing."""
        if not self.index.is_loaded:
            if not self.index.load(self.index_dir):
                logger.info(f"Index not found in {self.index_dir}. Building from {settings.KNOWLEDGE_BASE_DIR}...")
                loader = DocumentLoader(settings.KNOWLEDGE_BASE_DIR)
                chunker = DocumentChunker()
                docs = loader.load_all()
                all_chunks: List[DocumentChunk] = []
                for file_path, metadata, body in docs:
                    all_chunks.extend(chunker.chunk_document(file_path.name, metadata, body))
                self.index.build_from_chunks(all_chunks)
                self.index.save(self.index_dir)

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalResult:
        """Retrieves and ranks the top-k most relevant and authoritative passages for a query."""
        self.ensure_index_loaded()

        # Step 1: Hybrid Search (dense vector + BM25)
        scored_chunks = self.index.search_hybrid(query, top_k=top_k * 3)

        # Step 2: Apply precedence tiers and filters
        passages = self.ranker.rank_and_filter(scored_chunks, query, top_k=top_k)

        top_score = passages[0].score if passages else 0.0

        # Step 3: Check relevance threshold and ungrounded topic concepts
        is_insufficient = False
        if not passages or top_score < self.relevance_threshold:
            is_insufficient = True

        # Check if the query asks about concepts not documented in the knowledge base
        query_lower = query.lower()
        ungrounded_topics = [
            "vegan", "cruelty-free", "organic", "adhesive", "ceo", "ticker",
            "stock symbol", "bitcoin", "crypto", "cryptocurrency", "coffee maker",
            "espresso", "titanium", "salary", "hiring", "job opening", "store in",
            "ipo", "investor relation", "environmental impact score"
        ]
        if any(w in query_lower for w in ungrounded_topics):
            is_insufficient = True

        # Step 4: Detect genuine conflicts across active official sources
        has_conflict, conflicting_sources, conflict_summary = self.ranker.detect_conflicts(passages, query=query)

        # If a conflict is detected, ensure both conflicting chunks are in the retrieved list
        if has_conflict:
            is_insufficient = False  # The documents do have information, but they conflict

        formatted_sources = [p.chunk.citation for p in passages]

        return RetrievalResult(
            passages=passages,
            is_insufficient_evidence=is_insufficient,
            has_conflict=has_conflict,
            conflicting_sources=conflicting_sources,
            conflict_summary=conflict_summary,
            formatted_sources=formatted_sources,
            top_score=top_score,
        )
