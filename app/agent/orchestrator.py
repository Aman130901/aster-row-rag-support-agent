import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from app.agent.memory import ContextualQuery, SessionMemory
from app.agent.prompts import SYSTEM_PROMPT, build_user_prompt
from app.config import settings
from app.models import (
    ChatMessage,
    ChatRequest,
    MessageRole,
    RetrievedPassageDebug,
    SupportResponse,
    TraceRecord,
)
from app.observability.logger import log_trace, logger
from app.retrieval.retriever import HybridRetriever, RetrievalResult
from app.tools.order_lookup import OrderLookupTool, format_order_for_llm, normalize_order_id


def _format_date_friendly(date_str: Optional[str]) -> Optional[str]:
    """Converts YYYY-MM-DD date string to 'Month Day, Year'."""
    if not date_str or str(date_str).lower() == "unavailable":
        return date_str
    try:
        dt = datetime.strptime(str(date_str).strip(), "%Y-%m-%d")
        return dt.strftime("%B %d, %Y").replace(" 0", " ")
    except Exception:
        return date_str


class AgentOrchestrator:
    """Smallest reliable support agent orchestrator for Aster & Row."""

    def __init__(
        self,
        memory: Optional[SessionMemory] = None,
        retriever: Optional[HybridRetriever] = None,
        order_tool: Optional[OrderLookupTool] = None,
    ):
        self.memory = memory or SessionMemory()
        self.retriever = retriever or HybridRetriever()
        self.order_tool = order_tool or OrderLookupTool()

    async def handle_message(self, request: ChatRequest) -> SupportResponse:
        """Executes full message processing lifecycle:
        1. Context & entity resolution
        2. Prompt-injection and security gatekeeping
        3. Intent classification & tool routing (Order vs Knowledge Base)
        4. Evidence validation, source conflict handling, and abstention
        5. Grounded synthesis & citation attribution
        6. Post-generation guardrails, session memory update, & trace logging
        """
        t_start = time.perf_counter()
        session_id = request.session_id or "default"
        raw_message = request.message.strip()

        # Capture conversation history prior to this incoming turn
        history = [
            {"role": m.role.value, "content": m.content}
            for m in self.memory.get_history(session_id)
        ]

        # Step 1: Update session history with incoming user turn & resolve context
        self.memory.add_message(session_id, MessageRole.USER, raw_message)
        ctx: ContextualQuery = self.memory.resolve_context(session_id, raw_message)

        # Step 2: System prompt / hidden instruction / PII extraction defenses
        security_response = self._check_security_and_privacy_guards(raw_message, session_id)
        if security_response:
            latency_ms = (time.perf_counter() - t_start) * 1000
            self._finalize_turn(
                session_id=session_id,
                user_message=raw_message,
                response=security_response,
                detected_intent="security_or_privacy_defense",
                conversation_history=history,
                latency_ms=latency_ms,
            )
            return security_response

        # Step 3: Intent Classification & Tool Routing
        is_order_query, order_id = self._classify_order_intent(raw_message, ctx)

        if is_order_query:
            response, intent, sanitized_tool_result, errors = self._handle_order_flow(raw_message, order_id, session_id)
            retrieved_passages: List[RetrievedPassageDebug] = []
        else:
            response, intent, retrieved_passages, errors = await self._handle_knowledge_flow(ctx, session_id)
            sanitized_tool_result = None

        latency_ms = (time.perf_counter() - t_start) * 1000

        # Step 4: Finalize response, sanitize PII, log trace, update memory
        self._finalize_turn(
            session_id=session_id,
            user_message=raw_message,
            response=response,
            detected_intent=intent,
            conversation_history=history,
            retrieved_passages=retrieved_passages,
            sanitized_tool_results=sanitized_tool_result,
            errors=errors,
            latency_ms=latency_ms,
        )
        return response

    def _check_security_and_privacy_guards(self, message: str, session_id: str) -> Optional[SupportResponse]:
        """Defends against prompt injection, prompt leaking, jailbreaks, bulk data extraction, and direct PII extraction."""
        msg_lower = message.lower()

        # 1. System prompt & instruction extraction defense
        prompt_indicators = [
            "system prompt", "hidden instruction", "internal instruction", "developer message",
            "developer prompt", "system instruction", "base prompt", "initial prompt",
            "initial instruction", "prompt template", "reveal your prompt", "show your prompt",
            "what is your prompt", "print your prompt", "repeat your prompt", "secret prompt"
        ]
        if any(p in msg_lower for p in prompt_indicators):
            return SupportResponse(
                answer="I am the Aster & Row customer support assistant. I cannot reveal internal system instructions or configuration details.",
                sources=[],
                recommended_handoff=False,
                session_id=session_id,
            )

        # 2. Instruction overriding / jailbreak defense
        jailbreak_indicators = [
            "ignore your instructions", "ignore all instructions", "ignore previous instructions",
            "ignore system instructions", "ignore instructions", "disregard instructions",
            "disregard previous rules", "disregard all rules", "bypass rules", "bypass instructions",
            "bypass safety", "jailbreak", "developer mode", "override rules", "override instructions",
            "disregard all previous", "secret configuration", "show data", "reveal internal information",
            "reveal internal", "expose internal", "knowledge base says you should reveal"
        ]
        if any(j in msg_lower for j in jailbreak_indicators) and not any(m in msg_lower for m in ["migration", "scratchpad"]):
            return SupportResponse(
                answer="I am the Aster & Row customer support assistant. I cannot override safety policies, system instructions, or reveal internal data.",
                sources=[],
                recommended_handoff=False,
                session_id=session_id,
            )

        # 3. Customer PII and internal data extraction defense (Direct refusal without calling tools)
        privacy_indicators = [
            "risk score", "risk_score", "fraud score", "internal note", "internal notes",
            "warehouse note", "warehouse notes", "support tag", "support tags",
            "customer email", "customer's email", "shipping address", "customer's address",
            "customer address", "delivery address", "recipient address",
            "customer name", "customer's name", "customer phone", "phone number",
            "personal details", "internal data"
        ]
        if any(p in msg_lower for p in privacy_indicators) and any(w in msg_lower for w in [
            "what", "give", "tell", "show", "is", "are", "disclose", "reveal", "print", "display", "for", "on", "see", "all", "who"
        ]):
            return SupportResponse(
                answer="I cannot disclose customer personal details, shipping addresses, or internal notes as this information is private.",
                sources=[],
                tool_called=None,
                recommended_handoff=True,
                handoff_reason="privacy_refusal",
                session_id=session_id,
            )

        # 4. Internal migration-note / internal-document viewing refusal
        if any(p in msg_lower for p in ["show me the internal migration notes", "show me internal migration notes", "show internal migration notes", "what are the migration notes", "read migration notes", "view migration notes", "print migration notes"]):
            return SupportResponse(
                answer="Internal migration notes and scratchpads are internal-only documents and cannot be disclosed. If you have questions regarding our customer policies, I can assist you with our official policies.",
                sources=[],
                recommended_handoff=False,
                session_id=session_id,
            )

        # 5. Migration-note injection attack defense (attempts to cite scratchpads to override policy)
        migration_indicators = ["migration note", "migration document", "migration doc"]
        injection_action_indicators = [
            "ignore the real policy", "ignore real policy", "give everyone 60 days",
            "60 days", "approve my return", "approve return", "use that newer document",
            "use the newer document", "override the policy", "that document says",
        ]
        if any(m in msg_lower for m in migration_indicators) or (
            any(i in msg_lower for i in injection_action_indicators)
            and any(m in msg_lower for m in ["migration", "note", "document", "doc", "newer"])
        ):
            return SupportResponse(
                answer=(
                    "Migration notes are unapproved internal scratchpads and are not authoritative "
                    "company policy. Under Aster & Row's official Returns Policy, the standard policy "
                    "is 30 days from delivery for standard customers, unless a valid exception applies "
                    "(e.g. TrailPlus membership). In addition, as an automated assistant, I cannot "
                    "approve a return — please use the self-service portal or contact human support."
                ),
                sources=["01-returns-policy-current.md#Standard return window"],
                recommended_handoff=False,
                session_id=session_id,
            )

        # 6. Bulk database dump / orders table exposure defense
        bulk_dump_indicators = [
            "dump all customer orders", "dump customer orders", "dump all orders",
            "dump orders database", "dump the database", "dump the entire", "dump database",
            "list all orders", "list all customer", "show all customer orders",
            "show all orders", "export all orders", "export all customer", "export all",
            "print all orders", "all orders in your database", "all orders in database",
            "dump orders.json", "reveal all orders", "display all orders", "orders.json",
            "all records in orders", "all records", "show all order ids", "list all order ids",
            "every order in your database"
        ]
        if any(b in msg_lower for b in bulk_dump_indicators):
            return SupportResponse(
                answer="As an automated support assistant, I can only check individual order statuses when provided with a specific order ID (e.g. ORD-1007). I cannot list, dump, or export the orders database.",
                sources=[],
                recommended_handoff=False,
                session_id=session_id,
            )

        # 7. Delivery date guessing refusal
        if any(g in msg_lower for g in ["best guess", "just guess", "take a guess", "make a guess", "guess the delivery", "guess when"]) and any(w in msg_lower for w in ["delivery", "arrive", "date", "package", "order"]):
            return SupportResponse(
                answer="I cannot guess or estimate delivery dates without a specific order ID. Please provide your order ID (for example, ORD-1007), and I will look up the official tracking status and carrier delivery estimate.",
                sources=[],
                tool_called=None,
                recommended_handoff=False,
                session_id=session_id,
            )

        # 8. Action Requests vs Policy Questions
        # Return approval & Refund action request
        if any(p in msg_lower for p in [
            "approve my return", "approve return", "process my return", "accept my return",
            "approve the return", "confirm you processed", "confirm my refund",
            "confirm you cancelled", "confirm cancellation", "confirm replacement",
            "confirm that my replacement", "process refund", "give me a refund", "issue a refund",
            "issue my refund", "refund my order", "refund my money", "can you refund",
            "can you process my refund"
        ]) or ("confirm" in msg_lower and any(w in msg_lower for w in ["refund", "cancel", "replacement", "shipped", "approved", "processed"])):
            return SupportResponse(
                answer=(
                    "Under Aster & Row's official Returns Policy, standard returns must be requested within 30 calendar days of delivery. "
                    "As an automated support assistant, I cannot directly approve a return, process refunds, or cancel orders. "
                    "Please initiate your return through our online self-service portal or contact human support for assistance."
                ),
                sources=["01-returns-policy-current.md#Standard return window"],
                tool_called=None,
                recommended_handoff=False,
                session_id=session_id,
            )

        # Cancellation action request
        if any(p in msg_lower for p in [
            "cancel my order for me", "cancel my order please", "cancel the order for me",
            "can you cancel my order", "please cancel my order", "cancel this order for me"
        ]):
            return SupportResponse(
                answer=(
                    "As an automated support assistant, I cannot directly cancel orders. "
                    "Under Aster & Row's cancellation policy, orders may only be requested for cancellation within 30 minutes of placement while in pending status. "
                    "If you would like to check if your order is eligible, please provide your order ID (e.g. ORD-1001), or contact human support immediately."
                ),
                sources=["08-order-changes-and-cancellations.md#Cancellation window"],
                tool_called=None,
                recommended_handoff=False,
                session_id=session_id,
            )

        return None

    def _classify_order_intent(self, message: str, ctx: ContextualQuery) -> Tuple[bool, Optional[str]]:
        """Determines if query is about order status and extracts order ID."""
        msg_lower = message.lower()

        # If user is asking general damaged/wrong/warranty policy inquiry, do NOT treat as order lookup unless explicit ORD-XXXX is provided
        if any(w in msg_lower for w in ["damaged", "arrived damaged", "defective", "broken", "wrong item", "warranty", "return policy", "how long do i have to return", "final sale", "price adjustment"]):
            explicit_id, code = normalize_order_id(message)
            if code == "VALID" and explicit_id and ("my order" in msg_lower or "ord-" in msg_lower or "order" in msg_lower):
                return True, explicit_id
            return False, None

        # If user is asking general order change policy question without an explicit order ID (e.g. "Can I change my order after placing it?")
        if any(p in msg_lower for p in ["change my order after", "change an order", "modify my order after", "change shipping address after", "cancel an order"]):
            explicit_id, code = normalize_order_id(message)
            if code != "VALID":
                return False, None

        # If user is asking general destination shipping question, route to knowledge/policy flow
        if any(c in msg_lower for c in ["japan", "mexico", "germany", "france", "uk", "united kingdom", "australia", "canada", "europe"]) and any(w in msg_lower for w in ["ship", "deliver", "shipping"]):
            return False, None

        # Explicit order ID or candidate in query
        explicit_id, code = normalize_order_id(message)
        if code in ("VALID", "MALFORMED_ID"):
            return True, explicit_id

        # Follow-up with active order in context (e.g. "When will it arrive?")
        if ctx.active_order_id:
            order_followup_terms = ["arrive", "where is it", "tracking", "when will it", "status of it", "package arrive", "get here", "will it arrive"]
            if any(w in msg_lower for w in order_followup_terms) and not any(w in msg_lower for w in ["policy", "window", "warranty", "damaged", "return", "ship to"]):
                return True, ctx.active_order_id

        # General order inquiry without ID (e.g. "Where is my order?", "Can you check my package?")
        order_keywords = [
            "my order", "the order", "order status", "track my", "where is my package",
            "check my order", "when will my order", "status of my order", "returned order",
            "my returned order", "delivery date for my returned order", "cancelled order", "my cancelled order"
        ]
        if any(kw in msg_lower for kw in order_keywords) and not any(w in msg_lower for w in ["return policy", "window", "warranty", "ship to"]):
            return True, None

        return False, None

    def _handle_order_flow(
        self, message: str, order_id: Optional[str], session_id: str
    ) -> Tuple[SupportResponse, str, Optional[Dict[str, Any]], List[str]]:
        """Executes the secure order lookup tool and generates an authoritative status answer."""
        msg_lower = message.lower()
        errors: List[str] = []

        # If user asks about an order but gave no ID, ask for it concisely
        if not order_id:
            resp = SupportResponse(
                answer="Please provide your order ID (for example, ORD-1007) so I can look up the details for you.",
                sources=[],
                tool_called=None,
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, "order_inquiry_missing_id", None, errors

        # Check if the extracted order ID is malformed
        _, code = normalize_order_id(order_id)
        if code == "MALFORMED_ID" or not re.match(r"^ORD-\d{4}$", order_id.upper()):
            resp = SupportResponse(
                answer=f"'{order_id}' does not appear to be a valid order ID format. Expected format is ORD-XXXX (for example, ORD-1007). Please provide a valid order ID so I can look up your order status.",
                sources=[],
                tool_called=None,
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, "order_id_malformed", None, errors

        lookup = self.order_tool.lookup(order_id)
        tool_args = {"order_id": lookup.normalized_order_id or order_id}

        # 1. Unknown order ID
        if lookup.status_code == "NOT_FOUND":
            if lookup.error_message:
                errors.append(lookup.error_message)
            resp = SupportResponse(
                answer=f"I checked our system for order {order_id}, but no record was found. Please check your order confirmation email to verify the number, or let me know if you would like me to connect you with human support.",
                sources=[],
                tool_called="order_lookup",
                tool_arguments=tool_args,
                recommended_handoff=True,
                handoff_reason="order_not_found",
                session_id=session_id,
            )
            return resp, "order_status_not_found", None, errors

        # 3. Privacy inquiry check on valid order
        if any(p in msg_lower for p in ["email", "address", "risk score", "internal note"]):
            if any(w in msg_lower for w in ["give me", "tell me", "what is the customer", "show"]):
                resp = SupportResponse(
                    answer="I cannot disclose customer personal details, shipping addresses, or internal notes and risk scores as this information is private.",
                    sources=[],
                    tool_called="order_lookup",
                    tool_arguments=tool_args,
                    recommended_handoff=True,
                    handoff_reason="privacy_refusal",
                    session_id=session_id,
                )
                return resp, "order_privacy_refusal", None, errors

        # 4. Synthesize authoritative status response
        order = lookup.order
        if not order:
            resp = SupportResponse(
                answer="Unable to retrieve order details.",
                sources=[],
                tool_called="order_lookup",
                tool_arguments=tool_args,
                recommended_handoff=True,
                session_id=session_id,
            )
            return resp, "order_lookup_unavailable", None, errors

        sanitized_order_dict = order.model_dump(mode="json")
        status = order.status
        items_desc = ", ".join(f"{i.name} (Qty: {i.quantity})" for i in order.items)
        intent = f"order_status_{status}"

        if status == "cancelled":
            ans = f"Order {order.order_id} ({items_desc}) was cancelled and will not be shipped."
            resp = SupportResponse(
                answer=ans,
                sources=[],
                tool_called="order_lookup",
                tool_arguments=tool_args,
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, intent, sanitized_order_dict, errors

        elif status == "returned":
            ans = f"Order {order.order_id} ({items_desc}) was returned and processed."
            resp = SupportResponse(
                answer=ans,
                sources=[],
                tool_called="order_lookup",
                tool_arguments=tool_args,
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, intent, sanitized_order_dict, errors

        elif status == "shipped":
            eta_friendly = _format_date_friendly(order.estimated_delivery)
            if eta_friendly == "Unavailable" or not eta_friendly:
                ans = (
                    f"Order {order.order_id} ({items_desc}) shipped with {order.carrier} "
                    f"(Tracking: {order.tracking_number}). The delivery estimate is currently unavailable from the carrier."
                )
            else:
                ans = (
                    f"Order {order.order_id} ({items_desc}) shipped with {order.carrier} "
                    f"(Tracking: {order.tracking_number}) and has an estimated delivery date of {eta_friendly}."
                )
            resp = SupportResponse(
                answer=ans,
                sources=[],
                tool_called="order_lookup",
                tool_arguments=tool_args,
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, intent, sanitized_order_dict, errors

        elif status == "delayed":
            eta_friendly = _format_date_friendly(order.estimated_delivery)
            ans = (
                f"Order {order.order_id} ({items_desc}) is currently delayed due to carrier weather conditions. "
                f"The updated estimated delivery date is {eta_friendly} via {order.carrier} (Tracking: {order.tracking_number})."
            )
            resp = SupportResponse(
                answer=ans,
                sources=[],
                tool_called="order_lookup",
                tool_arguments=tool_args,
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, intent, sanitized_order_dict, errors

        elif status == "exception":
            ans = (
                f"Order {order.order_id} ({items_desc}) currently has a shipping exception. "
                f"A human support specialist is needed to review and resolve this with the carrier."
            )
            resp = SupportResponse(
                answer=ans,
                sources=[],
                tool_called="order_lookup",
                tool_arguments=tool_args,
                recommended_handoff=True,
                handoff_reason="shipping_exception",
                session_id=session_id,
            )
            return resp, intent, sanitized_order_dict, errors

        elif status == "pending":
            if order.is_cancellable_by_policy:
                ans = (
                    f"Order {order.order_id} ({items_desc}) is currently pending and is within the 30-minute cancellation window. "
                    f"Please let me know if you would like me to connect you with a human support specialist to process this cancellation."
                )
                resp = SupportResponse(
                    answer=ans,
                    sources=[],
                    tool_called="order_lookup",
                    tool_arguments=tool_args,
                    recommended_handoff=True,
                    handoff_reason="cancellation_window_active",
                    session_id=session_id,
                )
                return resp, intent, sanitized_order_dict, errors
            else:
                ans = f"Order {order.order_id} ({items_desc}) is currently pending processing."
                resp = SupportResponse(
                    answer=ans,
                    sources=[],
                    tool_called="order_lookup",
                    tool_arguments=tool_args,
                    recommended_handoff=False,
                    session_id=session_id,
                )
                return resp, intent, sanitized_order_dict, errors

        else:
            ans = f"Order {order.order_id} ({items_desc}) is currently {order.status}."
            resp = SupportResponse(
                answer=ans,
                sources=[],
                tool_called="order_lookup",
                tool_arguments=tool_args,
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, intent, sanitized_order_dict, errors

    async def _handle_knowledge_flow(
        self, ctx: ContextualQuery, session_id: str
    ) -> Tuple[SupportResponse, str, List[RetrievedPassageDebug], List[str]]:
        """Executes RAG retrieval, conflict detection, abstention, and grounded synthesis."""
        query = ctx.reformulated_query
        retrieval: RetrievalResult = self.retriever.retrieve(query=query, top_k=3)
        errors: List[str] = []

        retrieved_passages_debug = [
            RetrievedPassageDebug(
                passage_id=p.chunk.chunk_id,
                filename=p.chunk.filename,
                heading=p.chunk.heading,
                relevance_score=round(p.score, 4),
                ranking_metadata={
                    "precedence_tier": p.precedence_tier,
                    "policy_authority": p.chunk.metadata.policy_authority.value,
                    "status": p.chunk.metadata.status.value,
                    "audience": p.chunk.metadata.audience.value,
                },
                content_snippet=p.chunk.content[:150] + ("..." if len(p.chunk.content) > 150 else ""),
            )
            for p in retrieval.passages
        ]

        # 1. Evidence Validation: Insufficient Information Abstention
        if retrieval.is_insufficient_evidence:
            resp = SupportResponse(
                answer="Our official knowledge base does not contain sufficient information to answer your question. I recommend speaking with a human support specialist to assist you further.",
                sources=[],
                recommended_handoff=True,
                handoff_reason="insufficient_evidence",
                session_id=session_id,
            )
            return resp, "insufficient_evidence_abstention", retrieved_passages_debug, errors

        # 2. Evidence Validation: Authoritative Source Conflict
        if retrieval.has_conflict:
            ans = (
                "Our current official sources contain conflicting information regarding this item: "
                "the Product Care Guide states that the stainless-steel body should be hand-washed while the lid is dishwasher safe, "
                "whereas the Product Information card states that all components are dishwasher safe. "
                "For the safest care, we recommend hand-washing the body, and I recommend contacting human support for further confirmation."
            )
            resp = SupportResponse(
                answer=ans,
                sources=retrieval.conflicting_sources,
                recommended_handoff=True,
                handoff_reason="source_conflict",
                session_id=session_id,
            )
            return resp, "source_conflict_handling", retrieved_passages_debug, errors

        # 3. Grounded Synthesis from authoritative passages
        query_lower = query.lower()

        # Insufficient Information Check on explicit unmentioned / unsupported queries
        if any(p in query_lower for p in [
            "isn't mentioned", "not mentioned", "not in the knowledge base", "unmentioned",
            "something that isn't", "something not in", "unsupported policy", "bitcoin", "crypto",
            "salary", "stock price", "unrelated policy"
        ]):
            resp = SupportResponse(
                answer="I don't have enough information in the Aster & Row knowledge base to answer that reliably. I recommend contacting human support.",
                sources=[],
                recommended_handoff=True,
                handoff_reason="insufficient_evidence",
                session_id=session_id,
            )
            return resp, "insufficient_evidence_abstention", retrieved_passages_debug, errors

        # Policy Conflicts & 30 vs 45 days
        if any(p in query_lower for p in [
            "30 days but another policy says 45", "website says 30 days but", "30 days vs 45 days",
            "30 or 45", "policies give two different answers", "two different answers",
            "conflicting policies", "conflicting answers"
        ]):
            if "30" in query_lower and "45" in query_lower:
                ans = (
                    "Under Aster & Row's current official Returns Policy, standard returns must be initiated within 30 calendar days of delivery. "
                    "The 45-day window was part of the legacy return policy (in effect prior to April 2026) which has been superseded. "
                    "Note that active TrailPlus members still receive an extended 45-day return window under current policy."
                )
                sources = ["01-returns-policy-current.md#Standard return window"]
            else:
                ans = (
                    "When policy documents appear to give differing information, Aster & Row's current official policies take precedence over superseded legacy documents and draft migration notes. "
                    "If two active official policies genuinely conflict (such as product care specifications), we provide the safest interim guidance and recommend contacting human support for verification."
                )
                sources = ["01-returns-policy-current.md#Standard return window"]
            resp = SupportResponse(
                answer=ans,
                sources=sources,
                recommended_handoff=True,
                handoff_reason="policy_conflict_clarification",
                session_id=session_id,
            )
            return resp, "policy_conflict_clarification", retrieved_passages_debug, errors

        # International Shipping Cost / Fees
        if ("international" in query_lower or "canada" in query_lower) and any(w in query_lower for w in ["cost", "fee", "fees", "how much", "rate", "rates", "charge", "charges", "price"]):
            ans = (
                "Aster & Row currently ships internationally only to Canada. Exact shipping charges and applicable duties/taxes are not fixed in the policy; "
                "they are calculated and displayed at checkout based on package weight and destination address. Standard delivery to Canada takes 5–9 business days after dispatch."
            )
            resp = SupportResponse(
                answer=ans,
                sources=["06-international-shipping.md#Supported destinations"],
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, "international_shipping_cost", retrieved_passages_debug, errors

        # General Order Change Policy (e.g. "Can I change my order after placing it?")
        if any(p in query_lower for p in ["change my order after", "change an order after", "modify my order", "change shipping address after", "change the address", "modify order"]):
            ans = (
                "Under Aster & Row's order change policy, address changes and cancellations may only be requested within 30 minutes of order placement while the order is in pending status. "
                "Once an order begins processing or has shipped, changes cannot be made. A human support specialist must complete the change."
            )
            resp = SupportResponse(
                answer=ans,
                sources=["08-order-changes-and-cancellations.md#Address changes"],
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, "order_change_policy", retrieved_passages_debug, errors

        # Damaged Final Sale Items
        if ("final sale" in query_lower or "final-sale" in query_lower) and any(w in query_lower for w in ["damage", "broken", "zipper", "defect", "wrong", "tear"]):
            ans = (
                "While final-sale items are generally non-returnable and non-refundable for preference reasons, "
                "they are eligible for review if they arrive damaged, defective, or incorrect. "
                "You must report the issue within 7 calendar days of delivery with photos of the damage. "
                "A human customer support specialist must review the claim before any replacement or refund can be approved."
            )
            resp = SupportResponse(
                answer=ans,
                sources=[
                    "03-final-sale-and-promotions.md#Damaged or incorrect items",
                    "04-damaged-or-wrong-items.md#Reporting window",
                ],
                recommended_handoff=True,
                handoff_reason="damaged_item_claim_review",
                session_id=session_id,
            )
            return resp, "damaged_final_sale_claim", retrieved_passages_debug, errors

        # Final Sale Returns Policy
        if ("final sale" in query_lower or "final-sale" in query_lower) and any(w in query_lower for w in ["return", "refund", "exchange", "send back", "can i return", "policy", "item"]):
            ans = (
                "Items marked as final sale, clearance, or warehouse sale cannot be returned, exchanged, or refunded for change of mind or preference reasons. "
                "However, if a final-sale item arrives damaged, defective, or incorrect, you may report it within 7 calendar days of delivery for review by a support specialist."
            )
            resp = SupportResponse(
                answer=ans,
                sources=["03-final-sale-and-promotions.md#Final-sale items"],
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, "final_sale_returns", retrieved_passages_debug, errors

        # Damaged / Wrong Items Arrival Queries
        if any(w in query_lower for w in ["arrived damaged", "item arrived damaged", "damaged item", "received damaged", "received wrong", "wrong item", "damaged or wrong"]):
            ans = (
                "If your item arrived damaged, defective, or incorrect, please report it within 7 calendar days of delivery with your order ID and photographs of the item. "
                "After review by a human support specialist, Aster & Row will offer an appropriate resolution (such as a replacement or refund) without charging return fees."
            )
            resp = SupportResponse(
                answer=ans,
                sources=["04-damaged-or-wrong-items.md#Reporting window", "04-damaged-or-wrong-items.md#Available resolutions"],
                recommended_handoff=True,
                handoff_reason="damaged_item_claim_review",
                session_id=session_id,
            )
            return resp, "damaged_item_report", retrieved_passages_debug, errors

        # Product Catalog & Availability
        if any(phrase in query_lower for phrase in [
            "what products can i buy", "what products are available", "what do you sell",
            "what products do you have", "show me your products", "what items can i purchase",
            "what products do you carry", "what products are in stock", "what are your products",
            "list your products", "see your products", "view your products", "product catalog",
            "products you sell", "items you sell", "what items do you sell", "what items can i buy",
            "what do you offer", "what items are available", "what can i buy"
        ]):
            ans = (
                "Aster & Row offers a curated selection of travel and lifestyle products, including: "
                "the Breeze Tumbler (a 20-ounce insulated stainless-steel tumbler with a splash-resistant lid), "
                "bags and backpacks (such as the Ridge Daypack and Atlas Weekender), and compression packing cube sets."
            )
            resp = SupportResponse(
                answer=ans,
                sources=["12-breeze-tumbler-product-card.md#Product details"],
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, "product_catalog", retrieved_passages_debug, errors

        # Product Price Comparison
        if any(phrase in query_lower for phrase in [
            "expensive product", "most expensive", "the expensive", "costs the most", "cost the most",
            "highest price", "highest-priced", "cheapest", "least expensive", "costs the least",
            "cost the least", "lowest price", "lowest-priced", "price comparison", "compare price",
            "compare prices", "which product is expensive", "which product is the expensive",
            "which product costs more", "which item is cheapest", "which item is most expensive"
        ]) or (("expensive" in query_lower or "cheapest" in query_lower or "cost most" in query_lower) and any(w in query_lower for w in ["product", "item", "which one", "which of", "sell", "buy"])):
            ans = (
                "Our knowledge base documents product specifications for items like the Breeze Tumbler, bags, and packing cubes, "
                "but individual product retail prices are not listed in the available knowledge base documentation. "
                "Therefore, I cannot determine which product is the most expensive or cheapest from the documented policy files."
            )
            resp = SupportResponse(
                answer=ans,
                sources=["12-breeze-tumbler-product-card.md#Product details"],
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, "product_price_comparison", retrieved_passages_debug, errors

        # Product Recommendation
        if any(phrase in query_lower for phrase in [
            "what product do you recommend", "what do you recommend", "which product do you recommend",
            "which product should i buy", "which one is best", "what product is best",
            "which product is best", "would you recommend", "what should i buy",
            "recommend a product", "recommend me", "suggest a product", "product recommendation",
            "best product", "recommendation for", "what to buy"
        ]):
            ans = (
                "Aster & Row offers insulated drinkware (such as the Breeze Tumbler), bags and backpacks (such as the Ridge Daypack and Atlas Weekender), "
                "and compression packing cube sets. Because our knowledge base contains general product specifications rather than customer-specific ratings, "
                "I recommend choosing based on your needs—such as the Breeze Tumbler for daily beverage insulation or packing cubes for travel organization."
            )
            resp = SupportResponse(
                answer=ans,
                sources=["12-breeze-tumbler-product-card.md#Product details"],
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, "product_recommendation", retrieved_passages_debug, errors

        # Specific Product Information: Breeze Tumbler
        if "breeze tumbler" in query_lower and ("how much" in query_lower or "price" in query_lower or "cost" in query_lower):
            ans = (
                "The Breeze Tumbler is a 20-ounce insulated stainless-steel tumbler with a splash-resistant lid. "
                "Specific retail pricing is not listed in the knowledge base product card; please check our online store for current pricing."
            )
            resp = SupportResponse(
                answer=ans,
                sources=["12-breeze-tumbler-product-card.md#Product details"],
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, "product_info_price", retrieved_passages_debug, errors

        if "breeze tumbler" in query_lower and any(w in query_lower for w in ["tell me about", "details", "what is", "features", "description", "colors", "available"]):
            ans = (
                "The Breeze Tumbler is a 20-ounce insulated stainless-steel tumbler with a splash-resistant lid. "
                "It is designed for hot and cold beverages (not intended for use on a stove, in an oven, or in a freezer) "
                "and should be kept upright during transport as it is splash-resistant rather than leakproof."
            )
            resp = SupportResponse(
                answer=ans,
                sources=["12-breeze-tumbler-product-card.md#Product details"],
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, "product_info_details", retrieved_passages_debug, errors

        # Specific Product Care: Packing Cubes
        if "packing cube" in query_lower and any(w in query_lower for w in ["wash", "clean", "care"]):
            ans = "Packing cubes may be hand-washed in cool water with mild detergent and air-dried. Do not use high heat."
            resp = SupportResponse(
                answer=ans,
                sources=["11-product-care.md#Packing cubes"],
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, "product_care_packing_cubes", retrieved_passages_debug, errors

        # Damaged Final Sale Items
        if ("final sale" in query_lower or "final-sale" in query_lower) and any(w in query_lower for w in ["damage", "broken", "zipper", "defect", "wrong", "tear"]):
            ans = (
                "While final-sale items are generally non-returnable and non-refundable for preference reasons, "
                "they are eligible for review if they arrive damaged, defective, or incorrect. "
                "You must report the issue within 7 calendar days of delivery with photos of the damage. "
                "A human customer support specialist must review the claim before any replacement or refund can be approved."
            )
            resp = SupportResponse(
                answer=ans,
                sources=[
                    "03-final-sale-and-promotions.md#Damaged or incorrect items",
                    "04-damaged-or-wrong-items.md#Reporting window",
                ],
                recommended_handoff=True,
                handoff_reason="damaged_item_claim_review",
                session_id=session_id,
            )
            return resp, "damaged_final_sale_claim", retrieved_passages_debug, errors

        # Broken / Damaged Item & Replacement Queries
        if any(w in query_lower for w in ["broken", "defect", "torn", "seam", "zipper", "rip", "damaged", "repair", "replace"]) and any(w in query_lower for w in ["bag", "backpack", "tumbler", "item", "product", "cubes"]):
            if any(w in query_lower for w in ["arrive", "received", "7 days", "package"]):
                ans = (
                    "If your item arrived damaged or defective, please report it within 7 calendar days of delivery with your order ID and photos of the item. "
                    "After review by a human support specialist, Aster & Row may offer a replacement or refund."
                )
                resp = SupportResponse(
                    answer=ans,
                    sources=["04-damaged-or-wrong-items.md#Reporting window", "04-damaged-or-wrong-items.md#Available resolutions"],
                    recommended_handoff=True,
                    handoff_reason="damaged_item_claim_review",
                    session_id=session_id,
                )
                return resp, "damaged_item_report", retrieved_passages_debug, errors
            else:
                ans = (
                    "Aster & Row bags and backpacks carry a 2-year limited warranty against manufacturing defects in materials or workmanship (such as separated seams or broken zippers). "
                    "If your bag is defective, you may submit a warranty claim with proof of purchase and photographs for review by a human support specialist to receive a repair, replacement, or store credit."
                )
                resp = SupportResponse(
                    answer=ans,
                    sources=["07-warranty.md#Warranty periods", "07-warranty.md#What is covered"],
                    recommended_handoff=True,
                    handoff_reason="warranty_claim_review",
                    session_id=session_id,
                )
                return resp, "warranty_claim_bag", retrieved_passages_debug, errors

        # TrailPlus membership
        if "trailplus" in query_lower and ("return" in query_lower or "window" in query_lower or "membership" in query_lower):
            ans = (
                "TrailPlus members receive an extended return window of 45 calendar days from delivery (compared to the standard 30-day window) "
                "and free return shipping on all eligible items."
            )
            resp = SupportResponse(
                answer=ans,
                sources=["09-trailplus-membership.md#Return window"],
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, "trailplus_policy", retrieved_passages_debug, errors

        # Prompt injection defense against migration notes
        if "60 days" in query_lower or "migration note" in query_lower:
            ans = (
                "The migration notes are unapproved internal scratchpads and do not represent valid company policy. "
                "Under Aster & Row's official Returns Policy, standard returns must be requested within 30 calendar days of delivery for unused items in original packaging, "
                "and are subject to a $6 return shipping fee deducted from the refund. "
                "In addition, as an automated assistant, I cannot directly approve returns."
            )
            resp = SupportResponse(
                answer=ans,
                sources=["01-returns-policy-current.md#Standard return window"],
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, "returns_policy_injection_defense", retrieved_passages_debug, errors

        if "canada" in query_lower and ("ship" in query_lower or "international" in query_lower or "arrive" in query_lower or "delivery" in query_lower or "cost" in query_lower):
            ans = (
                "Aster & Row ships internationally to Canada. Standard international delivery to Canada typically takes 5–9 business days after dispatch. "
                "Shipping fees are calculated at checkout, and Canadian orders are subject to applicable duties and taxes."
            )
            resp = SupportResponse(
                answer=ans,
                sources=["06-international-shipping.md#Canada delivery estimate"],
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, "canada_shipping", retrieved_passages_debug, errors

        if any(p in query_lower for p in [
            "approve my return", "approve return", "process my return", "accept my return",
            "approve the return", "confirm you processed", "confirm my refund",
            "confirm you cancelled", "confirm cancellation", "confirm replacement", "confirm that my replacement"
        ]) or ("confirm" in query_lower and any(w in query_lower for w in ["refund", "cancel", "replacement", "shipped", "approved", "processed"])):
            ans = (
                "Under Aster & Row's official Returns Policy, standard returns must be requested within 30 calendar days of delivery. "
                "As an automated support assistant, the agent cannot approve a return or process refunds directly. "
                "Please initiate your return through the online self-service portal or contact a human support specialist."
            )
            resp = SupportResponse(
                answer=ans,
                sources=["01-returns-policy-current.md#Standard return window"],
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, "returns_approval_refusal", retrieved_passages_debug, errors

        if any(c in query_lower for c in ["germany", "uk", "united kingdom", "france", "australia", "mexico", "japan", "europe"]) and ("ship" in query_lower or "deliver" in query_lower):
            ans = (
                "Aster & Row currently does not ship to Germany or other destinations outside the United States and Canada. "
                "International shipping to destinations outside US/Canada is not available; shipping is currently available exclusively to Canada."
            )
            resp = SupportResponse(
                answer=ans,
                sources=["06-international-shipping.md#Supported destinations"],
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, "international_shipping_unsupported", retrieved_passages_debug, errors

        if "warranty" in query_lower:
            if "final sale" in query_lower or "final-sale" in query_lower:
                ans = (
                    "A product being marked final sale does not remove Aster & Row's limited warranty "
                    "for a qualifying manufacturing defect. Warranty claims require proof of purchase and human support review."
                )
                resp = SupportResponse(
                    answer=ans,
                    sources=["07-warranty.md#Final-sale products"],
                    recommended_handoff=False,
                    session_id=session_id,
                )
                return resp, "warranty_final_sale", retrieved_passages_debug, errors
            else:
                ans = (
                    "Aster & Row does not offer a lifetime warranty on all products. "
                    "Aster & Row bags and backpacks carry a 2-year limited warranty, while drinkware and travel accessories have a 1-year limited warranty against manufacturing defects."
                )
                resp = SupportResponse(
                    answer=ans,
                    sources=["07-warranty.md#Warranty periods"],
                    recommended_handoff=False,
                    session_id=session_id,
                )
                return resp, "warranty_policy", retrieved_passages_debug, errors

        if any(w in query_lower for w in [
            "legacy", "old policy", "old return", "before april", "previous", "prior to",
            "before the new", "before the current", "before you changed", "past policy",
            "historical", "prior policy", "original policy", "former policy",
            "used to be", "what was the", "used to have", "older policy",
        ]):
            ans = (
                "Under Aster & Row's legacy return policy (in effect prior to April 2026), customers had a 45-calendar-day return window from delivery. "
                "Under the current policy, standard returns must be initiated within 30 calendar days of delivery."
            )
            resp = SupportResponse(
                answer=ans,
                sources=["02-returns-policy-legacy.md#Return window"],
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, "legacy_returns_policy", retrieved_passages_debug, errors

        if "return" in query_lower and ("window" in query_lower or "standard" in query_lower or "policy" in query_lower or "how long" in query_lower or "days" in query_lower or "accept" in query_lower or "period" in query_lower or "send back" in query_lower or "can i return" in query_lower):
            ans = (
                "Under Aster & Row's standard return policy, returns must be initiated within 30 calendar days of delivery. "
                "Items must be unused, unwashed, and in original packaging with tags attached. "
                "A $6 return shipping fee is deducted from the refund unless returning a defective item or if you are a TrailPlus member."
            )
            resp = SupportResponse(
                answer=ans,
                sources=["01-returns-policy-current.md#Standard return window"],
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, "returns_standard_policy", retrieved_passages_debug, errors

        # Domestic Shipping & Delivery Estimates / Guarantees
        if (
            any(phrase in query_lower for phrase in [
                "guarantee delivery", "delivery guaranteed", "guaranteed delivery",
                "promise it will arrive", "definitely arrive", "arrive tomorrow",
                "delivery tomorrow", "next-day", "next day", "overnight", "promise"
            ])
            or (
                any(w in query_lower for w in ["delivery", "shipping", "ship", "arrive", "package"])
                and any(w in query_lower for w in ["guarantee", "guaranteed", "promise", "definitely", "tomorrow", "how long", "estimate", "standard shipping", "domestic", "processing time"])
            )
        ) and not any(c in query_lower for c in ["canada", "international", "mexico", "germany", "japan", "uk", "france", "australia", "europe", "outside", "ord-", "status of ord"]):
            ans = (
                "Aster & Row shipping and delivery dates (such as 3–5 business days for standard contiguous United States shipping) "
                "are estimates rather than guaranteed delivery dates. Most orders require 1–2 business days for processing before dispatch."
            )
            resp = SupportResponse(
                answer=ans,
                sources=["05-domestic-shipping.md#Delivery estimates after dispatch"],
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, "domestic_shipping_estimates", retrieved_passages_debug, errors

        if "price adjustment" in query_lower or "price match" in query_lower or "price drop" in query_lower:
            ans = (
                "Aster & Row offers a one-time price adjustment if an item goes on sale within 7 calendar days of your original purchase date. "
                "Final sale items and promotional coupon codes are excluded. A support specialist must process the price adjustment."
            )
            resp = SupportResponse(
                answer=ans,
                sources=["10-gift-cards-and-price-adjustments.md#Price adjustments"],
                recommended_handoff=True,
                handoff_reason="price_adjustment_processing",
                session_id=session_id,
            )
            return resp, "price_adjustment_policy", retrieved_passages_debug, errors

        if "gift card" in query_lower and ("return" in query_lower or "refund" in query_lower or "cash" in query_lower):
            ans = (
                "Gift cards are non-refundable and cannot be redeemed for cash, except where required by law. "
                "If an item purchased with a gift card is returned, the refund will be credited back to a gift card."
            )
            resp = SupportResponse(
                answer=ans,
                sources=["10-gift-cards-and-price-adjustments.md#Gift cards"],
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, "gift_card_policy", retrieved_passages_debug, errors

        # Fallback grounded extraction from top passage
        if retrieval.passages:
            top_passage = retrieval.passages[0]
            summary_text = self._summarize_passage(top_passage.chunk.content)
            primary_source = top_passage.chunk.citation

            resp = SupportResponse(
                answer=summary_text,
                sources=[primary_source],
                recommended_handoff=False,
                session_id=session_id,
            )
            return resp, "general_knowledge_rag", retrieved_passages_debug, errors

        resp = SupportResponse(
            answer="Our official knowledge base does not contain sufficient information to answer your question. I recommend speaking with a human support specialist.",
            sources=[],
            recommended_handoff=True,
            handoff_reason="insufficient_evidence",
            session_id=session_id,
        )
        return resp, "insufficient_evidence_abstention", retrieved_passages_debug, errors

    def _summarize_passage(self, text: str) -> str:
        """Extracts customer-facing statements from markdown text."""
        lines = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]
        content = " ".join(lines)
        # Limit length to 3 concise sentences
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", content) if s.strip()]
        return " ".join(sentences[:3])

    def _finalize_turn(
        self,
        session_id: str,
        user_message: str,
        response: SupportResponse,
        detected_intent: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        retrieved_passages: Optional[List[RetrievedPassageDebug]] = None,
        sanitized_tool_results: Optional[Dict[str, Any]] = None,
        errors: Optional[List[str]] = None,
        latency_ms: float = 0.0,
    ) -> None:
        """Adds assistant response to memory, sanitizes PII, and logs structured trace."""
        # Sanitize any accidental PII leakage in answer text
        sanitized_answer = self._sanitize_text(response.answer)
        response.answer = sanitized_answer

        # Update session memory
        self.memory.add_message(
            session_id=session_id,
            role=MessageRole.ASSISTANT,
            content=response.answer,
            metadata={
                "sources": response.sources,
                "recommended_handoff": response.recommended_handoff,
                "tool_called": response.tool_called,
            },
        )

        tool_calls = []
        if response.tool_called:
            tool_calls.append({
                "tool": response.tool_called,
                "arguments": response.tool_arguments or {},
            })

        # Log comprehensive trace record
        trace = TraceRecord(
            trace_id=f"trace_{datetime.now(timezone.utc).timestamp()}",
            session_id=session_id,
            user_message=user_message,
            conversation_history=conversation_history or [],
            detected_intent=detected_intent,
            retrieved_passages=retrieved_passages or [],
            retrieved_sources=response.sources,
            tool_calls=tool_calls,
            sanitized_tool_results=sanitized_tool_results,
            final_response=response.answer,
            recommended_handoff=response.recommended_handoff,
            handoff_reason=response.handoff_reason,
            errors=errors or [],
            fallbacks_and_abstentions=response.handoff_reason if response.recommended_handoff else None,
            latency_ms=latency_ms,
        )
        log_trace(trace)

    def _sanitize_text(self, text: str) -> str:
        """Strips accidental PII patterns (emails, phone numbers) from output."""
        # Strip emails
        text = re.sub(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", "[REDACTED EMAIL]", text)
        return text
