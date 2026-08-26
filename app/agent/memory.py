"""Session-based conversation memory, contextual entity tracking, and query resolution."""

import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from app.models import ChatMessage, MessageRole
from app.observability.logger import logger
from app.tools.order_lookup import normalize_order_id


class ContextualQuery:
    """Represents a resolved user query with multi-turn context."""

    def __init__(
        self,
        raw_query: str,
        reformulated_query: str,
        active_order_id: Optional[str] = None,
        active_topic: Optional[str] = None,
        is_followup: bool = False,
    ):
        self.raw_query = raw_query
        self.reformulated_query = reformulated_query
        self.active_order_id = active_order_id
        self.active_topic = active_topic
        self.is_followup = is_followup

    def __repr__(self) -> str:
        return (
            f"ContextualQuery(raw={self.raw_query!r}, reformulated={self.reformulated_query!r}, "
            f"order_id={self.active_order_id!r}, topic={self.active_topic!r}, followup={self.is_followup})"
        )


class SessionState:
    """Isolated state container for a single conversation session."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.created_at = datetime.now(timezone.utc)
        self.last_active_at = datetime.now(timezone.utc)
        self.messages: List[ChatMessage] = []
        self.active_order_id: Optional[str] = None
        self.active_topic: Optional[str] = None
        self.active_product: Optional[str] = None
        self.membership_tier: Optional[str] = None


class SessionMemory:
    """Manages isolated session memories with entity tracking and pronoun/topic resolution."""

    def __init__(self, max_turns: int = 8, session_ttl_seconds: int = 7200):
        self.max_turns = max_turns
        self.session_ttl_seconds = session_ttl_seconds
        self._sessions: Dict[str, SessionState] = {}

    def get_or_create_session(self, session_id: str) -> SessionState:
        """Retrieves an existing session state or initializes a new isolated session."""
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionState(session_id)
        session = self._sessions[session_id]
        session.last_active_at = datetime.now(timezone.utc)
        return session

    def add_message(
        self,
        session_id: str,
        role: MessageRole,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Appends a turn to the session and updates active entities."""
        session = self.get_or_create_session(session_id)
        msg = ChatMessage(
            role=role,
            content=content,
            timestamp=datetime.now(timezone.utc),
            metadata=metadata or {},
        )
        session.messages.append(msg)

        # Update entity tracking based on message content
        if role == MessageRole.USER:
            self._extract_entities_from_user_message(session, content)

        # Prune older turns beyond max_turns (each turn is user + assistant)
        max_messages = self.max_turns * 2
        if len(session.messages) > max_messages:
            session.messages = session.messages[-max_messages:]

    def _extract_entities_from_user_message(self, session: SessionState, text: str) -> None:
        """Inspects user input to update active entities (order ID, topic, products)."""
        # 1. Order ID extraction
        order_match, status = normalize_order_id(text)
        if status == "VALID" and order_match:
            session.active_order_id = order_match

        text_lower = text.lower()

        # 2. Topic extraction
        if any(w in text_lower for w in ["international", "shipping to", "ship to", "deliver to", "canada", "germany"]):
            session.active_topic = "international_shipping"
        elif any(w in text_lower for w in ["standard shipping", "domestic shipping", "shipping fee", "shipping cost"]):
            session.active_topic = "domestic_shipping"
        elif any(w in text_lower for w in ["return", "refund", "30 days", "45 days"]):
            session.active_topic = "returns_policy"
        elif any(w in text_lower for w in ["warranty", "lifetime warranty", "broken zipper", "defect"]):
            session.active_topic = "warranty"
        elif any(w in text_lower for w in ["gift card", "price adjustment", "price drop"]):
            session.active_topic = "gift_cards"
        elif any(w in text_lower for w in ["cancel", "address change", "change address", "cancellation"]):
            session.active_topic = "order_changes"
        elif any(w in text_lower for w in ["dishwasher", "hand-wash", "wash", "clean"]):
            session.active_topic = "product_care"
        elif any(w in text_lower for w in ["what products", "products do you sell", "what do you sell", "show me your products", "items do you sell", "catalog"]):
            session.active_topic = "product_catalog"

        # 3. Product extraction
        if "breeze tumbler" in text_lower or "tumbler" in text_lower:
            session.active_product = "Breeze Tumbler"
        elif "atlas weekender" in text_lower or "weekender" in text_lower:
            session.active_product = "Atlas Weekender"
        elif "ridge daypack" in text_lower or "daypack" in text_lower:
            session.active_product = "Ridge Daypack"
        elif "packing cube" in text_lower or "packing cubes" in text_lower:
            session.active_product = "Packing Cubes"

    def resolve_context(self, session_id: str, query: str) -> ContextualQuery:
        """Resolves referents, pronouns, and topic context for the current user query."""
        session = self.get_or_create_session(session_id)
        query_strip = query.strip()
        query_lower = query_strip.lower()

        # Check if query contains an explicit order ID
        explicit_order_id, code = normalize_order_id(query_strip)
        active_order_id = explicit_order_id if code == "VALID" else session.active_order_id

        # Detect pronoun or follow-up referents
        is_pronoun_followup = bool(re.search(r"\b(it|its|my order|the order|that order|that item|this item|which one|which product)\b", query_lower))
        is_concise_followup = len(query_strip.split()) <= 6 or query_lower.startswith(("what about", "how about", "and for", "what if", "does it", "is it", "when will it", "which one", "how much"))

        reformulated = query_strip
        is_followup = False

        # 1. Order follow-ups (e.g. "When will it arrive?" after "Where is ORD-1007?")
        if (is_pronoun_followup or "arrive" in query_lower or "tracking" in query_lower or "cancel" in query_lower) and active_order_id:
            if not explicit_order_id:
                reformulated = f"{query_strip} (regarding order {active_order_id})"
                is_followup = True

        # 2. International shipping follow-up (e.g. "What about Canada?" after "Do you ship internationally?")
        elif session.active_topic == "international_shipping" and any(country in query_lower for country in ["canada", "germany", "uk", "france", "australia", "mexico"]):
            if "shipping" not in query_lower:
                reformulated = f"International shipping: {query_strip}"
                is_followup = True

        # 3. Policy exception follow-ups (e.g. "What about final sale items?" after returns inquiry)
        elif session.active_topic == "returns_policy" and is_concise_followup:
            if any(w in query_lower for w in ["final sale", "damaged", "trailplus", "exception", "gift card"]):
                reformulated = f"Returns policy: {query_strip}"
                is_followup = True

        # 4. Product catalog / price comparison / recommendation follow-up
        elif session.active_topic == "product_catalog" and (is_pronoun_followup or is_concise_followup):
            if any(w in query_lower for w in ["expensive", "cheapest", "cost", "price", "highest", "least"]):
                reformulated = f"Product price comparison: {query_strip}"
                is_followup = True
            elif any(w in query_lower for w in ["recommend", "best", "should i buy"]):
                reformulated = f"Product recommendation: {query_strip}"
                is_followup = True

        # 5. Product care follow-up
        elif session.active_product and any(w in query_lower for w in ["dishwasher", "wash", "clean", "microwave", "stove"]):
            if session.active_product.lower() not in query_lower:
                reformulated = f"{session.active_product} care: {query_strip}"
                is_followup = True

        # 6. Specific product info follow-up (e.g. "How much is it?" after "Tell me about the Breeze Tumbler")
        elif session.active_product and (is_pronoun_followup or is_concise_followup):
            if any(w in query_lower for w in ["how much", "cost", "price", "leakproof", "size", "ounce", "capacity", "color", "colors", "material", "made of"]):
                if session.active_product.lower() not in query_lower:
                    reformulated = f"{session.active_product}: {query_strip}"
                    is_followup = True

        return ContextualQuery(
            raw_query=query_strip,
            reformulated_query=reformulated,
            active_order_id=active_order_id,
            active_topic=session.active_topic,
            is_followup=is_followup,
        )

    def get_history(self, session_id: str) -> List[ChatMessage]:
        """Returns turn history for the session."""
        session = self._sessions.get(session_id)
        return list(session.messages) if session else []

    def get_active_order_id(self, session_id: str) -> Optional[str]:
        """Returns the last active order ID for the session."""
        session = self._sessions.get(session_id)
        return session.active_order_id if session else None

    def clear(self, session_id: Optional[str] = None) -> None:
        """Clears memory for a specific session or all sessions."""
        if session_id:
            self._sessions.pop(session_id, None)
        else:
            self._sessions.clear()

    def cleanup_expired_sessions(self) -> int:
        """Removes sessions that have been inactive longer than session_ttl_seconds."""
        now = datetime.now(timezone.utc)
        expired = [
            sid
            for sid, s in self._sessions.items()
            if (now - s.last_active_at).total_seconds() > self.session_ttl_seconds
        ]
        for sid in expired:
            del self._sessions[sid]
        return len(expired)
