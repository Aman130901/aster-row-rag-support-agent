"""Pydantic data models for the Aster & Row AI Support Agent."""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Knowledge Base & Retrieval Models
# ---------------------------------------------------------------------------

class DocumentStatus(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    DRAFT = "draft"


class PolicyAuthority(str, Enum):
    OFFICIAL = "official"
    NONE = "none"


class DocumentAudience(str, Enum):
    CUSTOMER = "customer"
    INTERNAL = "internal"


class DocumentMetadata(BaseModel):
    """Metadata parsed from YAML front matter in knowledge-base Markdown files."""
    document_id: str
    title: str
    status: DocumentStatus = DocumentStatus.ACTIVE
    effective_date: Optional[str] = None
    last_reviewed: Optional[str] = None
    superseded_date: Optional[str] = None
    audience: DocumentAudience = DocumentAudience.CUSTOMER
    policy_authority: PolicyAuthority = PolicyAuthority.OFFICIAL
    supersedes: Optional[str] = None
    superseded_by: Optional[str] = None
    customer_answering: bool = True


class DocumentChunk(BaseModel):
    """A discrete section of a knowledge-base document."""
    chunk_id: str
    document_id: str
    filename: str
    title: str
    heading: str
    content: str
    metadata: DocumentMetadata

    @property
    def citation(self) -> str:
        """Formatted source citation (e.g. '01-returns-policy-current.md#Standard return window')."""
        if self.heading:
            return f"{self.filename}#{self.heading}"
        return self.filename

    @property
    def source_attribution(self) -> str:
        """Formatted source citation matching 'Source: filename \\nSection: heading'."""
        if self.heading:
            return f"Source: {self.filename}\nSection: {self.heading}"
        return f"Source: {self.filename}"


class RetrievedPassage(BaseModel):
    """A retrieved document chunk with retrieval metadata and relevance scoring."""
    chunk: DocumentChunk
    score: float
    precedence_tier: int = 1


class RetrievalResult(BaseModel):
    """Result of a knowledge-base retrieval query."""
    passages: List[RetrievedPassage] = Field(default_factory=list)
    is_insufficient_evidence: bool = False
    has_conflict: bool = False
    conflicting_sources: List[str] = Field(default_factory=list)
    conflict_summary: Optional[str] = None
    formatted_sources: List[str] = Field(default_factory=list)
    top_score: float = 0.0


# ---------------------------------------------------------------------------
# Order & Tool Models
# ---------------------------------------------------------------------------

class CustomerSafeItem(BaseModel):
    """Customer-safe item summary within an order."""
    name: str
    quantity: int
    final_sale: bool = False
    sku: Optional[str] = None


class CustomerSafeOrder(BaseModel):
    """Sanitized order data that can be safely presented to the customer or LLM.
    
    CRITICAL: Never include customer.name, customer.email, customer.shipping_address,
    or internal notes/risk scores in this model.
    """
    order_id: str
    membership_tier: str
    items: List[CustomerSafeItem] = Field(default_factory=list)
    placed_at: str
    status: str
    status_updated_at: str
    shipped_at: Optional[str] = None
    delivered_at: Optional[str] = None
    carrier: Optional[str] = None
    tracking_number: Optional[str] = None
    estimated_delivery: Optional[str] = None
    customer_safe_message: Optional[str] = None
    is_cancellable_by_policy: bool = False
    requires_human_support: bool = False


class OrderLookupResult(BaseModel):
    """Result of an order-status lookup."""
    found: bool
    order: Optional[CustomerSafeOrder] = None
    normalized_order_id: Optional[str] = None
    status_code: Optional[str] = None
    error_message: Optional[str] = None
    recommended_handoff: bool = False


# ---------------------------------------------------------------------------
# Conversation & Agent Request/Response Models
# ---------------------------------------------------------------------------

class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class ChatMessage(BaseModel):
    """A single turn in a conversation."""
    role: MessageRole
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    """Incoming user chat request."""
    message: str
    session_id: Optional[str] = "default"


class SupportResponse(BaseModel):
    """Final grounded response returned by the support agent."""
    answer: str
    sources: List[str] = Field(
        default_factory=list,
        description="Source citations identifying filename and heading",
    )
    recommended_handoff: bool = Field(
        default=False,
        description="Whether a human support agent handoff is recommended",
    )
    handoff_reason: Optional[str] = Field(
        default=None,
        description="Reason for human handoff if recommended",
    )
    tool_called: Optional[str] = Field(
        default=None,
        description="Name of tool invoked, if any",
    )
    tool_arguments: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Arguments passed to tool invocation, if any",
    )
    session_id: Optional[str] = None


# ---------------------------------------------------------------------------
# Observability & Trace Models
# ---------------------------------------------------------------------------

class RetrievedPassageDebug(BaseModel):
    """Detailed retrieved passage metadata for observability and debug traces."""
    passage_id: str
    filename: str
    heading: str
    relevance_score: float
    ranking_metadata: Dict[str, Any] = Field(default_factory=dict)
    content_snippet: str = ""


class TraceRecord(BaseModel):
    """Structured audit/telemetry trace record for a single conversation turn."""
    trace_id: str
    request_id: Optional[str] = None
    session_id: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    user_message: str
    conversation_history: List[Dict[str, str]] = Field(default_factory=list)
    detected_intent: Optional[str] = None
    retrieved_passages: List[RetrievedPassageDebug] = Field(default_factory=list)
    retrieved_sources: List[str] = Field(default_factory=list)
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)
    sanitized_tool_results: Optional[Dict[str, Any]] = None
    final_response: str
    recommended_handoff: bool = False
    handoff_reason: Optional[str] = None
    errors: List[str] = Field(default_factory=list)
    fallbacks_and_abstentions: Optional[str] = None
    latency_ms: float = 0.0


# ---------------------------------------------------------------------------
# Health & Status Models
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    """Service health status."""
    status: str = "ok"
    app_name: str
    version: str
    snapshot_at: datetime
