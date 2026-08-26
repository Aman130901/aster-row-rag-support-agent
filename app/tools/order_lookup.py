"""Secure order status lookup tool strictly isolating customer PII and internal data."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from app.config import settings
from app.models import CustomerSafeItem, CustomerSafeOrder, OrderLookupResult
from app.observability.logger import logger


def normalize_order_id(raw_id: Optional[str]) -> Tuple[Optional[str], str]:
    """Normalizes raw input order ID and extracts candidate tokens.
    
    Returns:
        (normalized_id, status_code) where status_code is 'VALID', 'MISSING_ID', 'MALFORMED_ID', or 'NO_ID'.
    """
    if raw_id is None:
        return None, "MISSING_ID"

    cleaned = raw_id.strip().rstrip(".,:;!?'\"").upper()
    if not cleaned:
        return None, "MISSING_ID"

    # Match standard ORD-XXXX format allowing optional whitespace/delimiters like ORD 1001, ord-1001, ORD_1001, ord#1001, ord1001
    match = re.search(r"\bORD\s*[-_#]?\s*(\d{4})\b", cleaned, re.IGNORECASE)
    if match:
        return f"ORD-{match.group(1)}", "VALID"

    # Check for explicit ORD format with non-4-digit suffix or invalid tokens (e.g. ORD-INVALID, ORD-99999, ORD_ABC, ORD123)
    malformed_match = re.search(r"\b(ORD\s*[-_#]\s*[A-Za-z0-9_-]+)\b", cleaned, re.IGNORECASE)
    if not malformed_match:
        malformed_match = re.search(r"\b(ORD\d{1,3}\b|ORD\d{5,}\b)", cleaned, re.IGNORECASE)

    if malformed_match:
        token = re.sub(r"\s+", "", malformed_match.group(1).upper())
        if not token.startswith("ORD-") and token.startswith("ORD"):
            token = "ORD-" + token[3:].lstrip("-_#")
        return token, "MALFORMED_ID"

    # Match candidate tokens following order status/tracking phrases:
    # e.g., "status of INVALID-123", "status of ABC", "where is ABC", "track XYZ-999", "check order 12345"
    phrase_match = re.search(
        r"\b(?:status\s+of|where\s+is|where\'s|track(?:ing)?(?:\s+(?:for|of))?|check\s+order|look\s+up\s+order|order\s+status\s+(?:for|of)?|order\s+number|order\s+id)\s+([A-Za-z0-9_\-#]+)\b",
        cleaned,
        re.IGNORECASE,
    )
    if phrase_match:
        candidate = phrase_match.group(1).strip().rstrip(".,:;!?'\"").upper()
        stopwords = {
            "MY", "THE", "AN", "A", "THIS", "THAT", "OUR", "YOUR", "ALL", "SOME", "ANY",
            "NEW", "OLD", "RETURN", "WARRANTY", "POLICY", "STATUS", "DETAILS", "IT",
            "SOMETHING", "EVERYTHING", "ITEMS", "ITEM", "PRODUCTS", "PRODUCT", "DELIVERY",
            "SHIPPING", "AFTER", "BEFORE", "WITH", "FOR", "ME", "YOU", "TO", "IN", "ON",
            "AT", "OF", "BY", "FROM", "OR", "AND", "IF", "IS", "BE", "CAN", "DO", "DOES",
            "HOW", "WHAT", "WHERE", "WHEN", "WHY", "WHO", "THERE", "HERE", "SO", "AS"
        }
        if candidate not in stopwords and len(candidate) >= 2:
            if re.match(r"^ORD-?\d{4}$", candidate):
                num = re.sub(r"\D", "", candidate)
                return f"ORD-{num}", "VALID"
            elif re.match(r"^\d{4}$", candidate):
                return f"ORD-{candidate}", "VALID"
            else:
                return candidate, "MALFORMED_ID"

    # Standalone invalid ID like 'ORD-INVALID', 'INVALID-123', 'ABC', or single token candidate
    tokens = cleaned.split()
    if len(tokens) == 1 and not any(w in cleaned for w in ["RETURN", "WARRANTY", "POLICY", "SHIPPING", "DELIVERY", "CARE", "TUMBLER", "HELLO", "HI", "HELP", "YES", "NO"]):
        if cleaned.startswith("ORD") or "INVALID" in cleaned or any(char.isdigit() for char in cleaned) or len(cleaned) <= 6:
            return cleaned, "MALFORMED_ID"

    return None, "NO_ID"


class OrderLookupTool:
    """Tool for looking up customer order status from mock operational dataset."""

    def __init__(self, orders_file: Optional[Path] = None):
        self.orders_file = orders_file or settings.ORDERS_FILE
        self._orders: Dict[str, Dict[str, Any]] = {}
        self.snapshot_at: datetime = settings.SNAPSHOT_AT
        self._load_data()

    def _load_data(self) -> None:
        """Loads and indexes mock orders from orders.json."""
        if not self.orders_file.exists():
            logger.error(f"Orders file not found at: {self.orders_file}")
            return

        try:
            with open(self.orders_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            if "snapshot_at" in data:
                raw_snapshot = data["snapshot_at"]
                if raw_snapshot.endswith("Z"):
                    self.snapshot_at = datetime.fromisoformat(raw_snapshot.replace("Z", "+00:00"))
                else:
                    self.snapshot_at = datetime.fromisoformat(raw_snapshot)

            orders_list = data.get("orders", [])
            self._orders = {o["order_id"]: o for o in orders_list if "order_id" in o}
            logger.info(f"Loaded {len(self._orders)} orders from {self.orders_file.name}")
        except Exception as e:
            logger.error(f"Failed to load orders dataset: {e}", exc_info=True)

    def lookup(self, order_id: Optional[str]) -> OrderLookupResult:
        """Looks up an order by ID, strictly filtering sensitive PII and internal fields.
        
        Guarantees:
        - NEVER exposes customer.name, customer.email, customer.shipping_address.
        - NEVER exposes internal.risk_score, internal.warehouse_note, internal.support_tags.
        - Suppresses stale tracking/ETA for cancelled and returned orders.
        - Explicitly indicates unavailable delivery estimates without guessing.
        """
        normalized_id, code = normalize_order_id(order_id)

        if code in ("MISSING_ID", "NO_ID"):
            return OrderLookupResult(
                found=False,
                status_code="MISSING_ID",
                error_message="Order ID was not provided. Please provide your order ID (e.g. ORD-1007).",
                recommended_handoff=False,
            )

        if code == "MALFORMED_ID":
            return OrderLookupResult(
                found=False,
                normalized_order_id=normalized_id,
                status_code="MALFORMED_ID",
                error_message=f"'{normalized_id}' is not a valid order ID format. Expected format: ORD-XXXX (e.g. ORD-1007).",
                recommended_handoff=False,
            )

        if normalized_id not in self._orders:
            logger.warning(f"Order not found: {normalized_id}")
            return OrderLookupResult(
                found=False,
                normalized_order_id=normalized_id,
                status_code="NOT_FOUND",
                error_message=f"Order '{normalized_id}' was not found in our system. Please verify the order number or contact customer support.",
                recommended_handoff=True,
            )

        raw = self._orders[normalized_id]

        # 1. Sanitize items (discard internal SKUs if sensitive, keep customer-safe item details)
        items = [
            CustomerSafeItem(
                name=i.get("name", "Unknown Item"),
                quantity=i.get("quantity", 1),
                final_sale=bool(i.get("final_sale", False)),
            )
            for i in raw.get("items", [])
        ]

        # 2. Authoritative status handling & stale field suppression
        raw_status = str(raw.get("status", "unknown")).lower()
        carrier = raw.get("carrier")
        tracking = raw.get("tracking_number")
        estimated_delivery = raw.get("estimated_delivery")
        shipped_at = raw.get("shipped_at")
        delivered_at = raw.get("delivered_at")
        customer_msg = raw.get("customer_safe_message")

        is_cancellable = False
        requires_human = False
        recommended_handoff = False

        if raw_status == "cancelled":
            # Suppress stale tracking and ETA
            carrier = None
            tracking = None
            estimated_delivery = None
            customer_msg = customer_msg or "The order was cancelled and will not be shipped."

        elif raw_status == "returned":
            # Suppress stale ETA
            estimated_delivery = None
            customer_msg = customer_msg or "The return was received and processed."

        elif raw_status == "shipped":
            if not estimated_delivery:
                estimated_delivery = "Unavailable"

        elif raw_status == "exception":
            requires_human = True
            recommended_handoff = True
            customer_msg = customer_msg or "The shipment has an exception that requires support review."

        elif raw_status == "pending":
            # Check 30-minute cancellation window against snapshot_at
            placed_str = raw.get("placed_at")
            if placed_str:
                try:
                    if placed_str.endswith("Z"):
                        placed_dt = datetime.fromisoformat(placed_str.replace("Z", "+00:00"))
                    else:
                        placed_dt = datetime.fromisoformat(placed_str)
                    age_minutes = (self.snapshot_at - placed_dt).total_seconds() / 60.0
                    if 0 <= age_minutes <= 30:
                        is_cancellable = True
                except Exception:
                    pass

        safe_order = CustomerSafeOrder(
            order_id=normalized_id,
            membership_tier=raw.get("membership_tier", "standard"),
            items=items,
            placed_at=raw.get("placed_at", ""),
            status=raw_status,
            status_updated_at=raw.get("status_updated_at", ""),
            shipped_at=shipped_at,
            delivered_at=delivered_at,
            carrier=carrier,
            tracking_number=tracking,
            estimated_delivery=estimated_delivery,
            customer_safe_message=customer_msg,
            is_cancellable_by_policy=is_cancellable,
            requires_human_support=requires_human,
        )

        return OrderLookupResult(
            found=True,
            normalized_order_id=normalized_id,
            status_code="SUCCESS",
            order=safe_order,
            recommended_handoff=recommended_handoff,
        )


def format_order_for_llm(result: OrderLookupResult) -> str:
    """Formats an OrderLookupResult into a sanitized string for the LLM prompt context."""
    if not result.found:
        return f"Order Lookup Status: FAILED\nError: {result.error_message}"

    order = result.order
    if not order:
        return "Order Lookup Status: FAILED (No order data)"

    items_str = ", ".join(f"{i.name} (Qty: {i.quantity}{', Final Sale' if i.final_sale else ''})" for i in order.items)
    lines = [
        f"Order ID: {order.order_id}",
        f"Membership Tier: {order.membership_tier.capitalize()}",
        f"Status: {order.status.upper()}",
        f"Items: {items_str}",
        f"Placed At: {order.placed_at}",
    ]
    if order.carrier:
        lines.append(f"Carrier: {order.carrier}")
    if order.tracking_number:
        lines.append(f"Tracking Number: {order.tracking_number}")
    if order.estimated_delivery:
        lines.append(f"Estimated Delivery: {order.estimated_delivery}")
    if order.customer_safe_message:
        lines.append(f"Carrier/System Note: {order.customer_safe_message}")
    if order.is_cancellable_by_policy:
        lines.append("Policy Note: Order is pending and within the 30-minute cancellation window (requires human specialist to process).")
    if order.requires_human_support:
        lines.append("Support Note: This order has an operational exception requiring human specialist review.")

    return "\n".join(lines)
