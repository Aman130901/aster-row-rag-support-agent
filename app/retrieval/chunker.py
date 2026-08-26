"""Markdown section-level chunker preserving document and heading hierarchy."""

import re
from typing import List
from app.models import DocumentChunk, DocumentMetadata


class DocumentChunker:
    """Splits Markdown content into section chunks based on markdown headings."""

    def chunk_document(
        self,
        filename: str,
        metadata: DocumentMetadata,
        body: str,
    ) -> List[DocumentChunk]:
        """Splits markdown body by ## headings while preserving context and document title."""
        chunks: List[DocumentChunk] = []
        lines = body.splitlines()
        
        current_heading = ""
        current_lines: List[str] = []
        chunk_index = 0

        for line in lines:
            if line.startswith("# "):
                # Top level title, continue
                continue
            elif line.startswith("## "):
                # New section heading
                if current_lines and any(l.strip() for l in current_lines):
                    content = "\n".join(current_lines).strip()
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{metadata.document_id}-{chunk_index}",
                            document_id=metadata.document_id,
                            filename=filename,
                            title=metadata.title,
                            heading=current_heading,
                            content=content,
                            metadata=metadata,
                        )
                    )
                    chunk_index += 1
                current_heading = line.replace("##", "").strip()
                current_lines = []
            else:
                current_lines.append(line)

        if current_lines and any(l.strip() for l in current_lines):
            content = "\n".join(current_lines).strip()
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{metadata.document_id}-{chunk_index}",
                    document_id=metadata.document_id,
                    filename=filename,
                    title=metadata.title,
                    heading=current_heading,
                    content=content,
                    metadata=metadata,
                )
            )

        return chunks
