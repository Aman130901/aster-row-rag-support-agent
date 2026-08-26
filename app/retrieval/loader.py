"""Knowledge base document loader and front matter parser."""

from pathlib import Path
from typing import Dict, List, Tuple
import yaml
from app.models import DocumentMetadata, DocumentStatus, DocumentAudience, PolicyAuthority
from app.observability.logger import logger


class DocumentLoader:
    """Loads and parses Markdown files with YAML front matter from knowledge-base/."""

    def __init__(self, kb_dir: Path):
        self.kb_dir = kb_dir

    def load_document(self, file_path: Path) -> Tuple[DocumentMetadata, str]:
        """Reads a single markdown file, parsing its YAML front matter and body text."""
        raw_text = file_path.read_text(encoding="utf-8")
        if raw_text.startswith("---"):
            parts = raw_text.split("---", 2)
            if len(parts) >= 3:
                front_matter_raw = parts[1]
                body = parts[2].strip()
                front_matter = yaml.safe_load(front_matter_raw) or {}
                
                metadata = DocumentMetadata(
                    document_id=front_matter.get("document_id", file_path.stem),
                    title=front_matter.get("title", file_path.stem),
                    status=DocumentStatus(front_matter.get("status", "active")),
                    effective_date=str(front_matter.get("effective_date")) if front_matter.get("effective_date") else None,
                    last_reviewed=str(front_matter.get("last_reviewed")) if front_matter.get("last_reviewed") else None,
                    superseded_date=str(front_matter.get("superseded_date")) if front_matter.get("superseded_date") else None,
                    audience=DocumentAudience(front_matter.get("audience", "customer")),
                    policy_authority=PolicyAuthority(front_matter.get("policy_authority", "official")),
                    supersedes=front_matter.get("supersedes"),
                    superseded_by=front_matter.get("superseded_by"),
                    customer_answering=front_matter.get("customer_answering", True),
                )
                return metadata, body

        metadata = DocumentMetadata(
            document_id=file_path.stem,
            title=file_path.stem,
        )
        return metadata, raw_text.strip()

    def load_all(self) -> List[Tuple[Path, DocumentMetadata, str]]:
        """Loads all markdown documents from the knowledge-base directory."""
        results = []
        for file_path in sorted(self.kb_dir.glob("*.md")):
            try:
                metadata, body = self.load_document(file_path)
                results.append((file_path, metadata, body))
            except Exception as e:
                logger.error(f"Error loading {file_path}: {e}")
        return results
