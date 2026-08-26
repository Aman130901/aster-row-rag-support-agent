"""Script to build and persist the knowledge-base vector and lexical index."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.observability.logger import logger
from app.retrieval.chunker import DocumentChunker
from app.retrieval.index import KnowledgeIndex
from app.retrieval.loader import DocumentLoader


def main():
    """Loads all knowledge base documents, chunks them, builds the persistent index, and saves to disk."""
    logger.info(f"Loading knowledge base from: {settings.KNOWLEDGE_BASE_DIR}")
    loader = DocumentLoader(settings.KNOWLEDGE_BASE_DIR)
    chunker = DocumentChunker()

    docs = loader.load_all()
    logger.info(f"Loaded {len(docs)} documents.")

    all_chunks = []
    for file_path, metadata, body in docs:
        chunks = chunker.chunk_document(file_path.name, metadata, body)
        all_chunks.extend(chunks)
        logger.info(
            f"Doc: {file_path.name:38} | Status: {metadata.status.value:10} | "
            f"Authority: {metadata.policy_authority.value:8} | Chunks: {len(chunks)}"
        )

    logger.info(f"Total chunks generated: {len(all_chunks)}")

    index = KnowledgeIndex()
    index.build_from_chunks(all_chunks)
    index.save(settings.INDEX_DIR)

    print(f"\n========================================================")
    print(f" INDEX BUILD COMPLETE: {len(docs)} documents, {len(all_chunks)} chunks.")
    print(f" Index persisted to: {settings.INDEX_DIR}")
    print(f"========================================================\n")


if __name__ == "__main__":
    main()
