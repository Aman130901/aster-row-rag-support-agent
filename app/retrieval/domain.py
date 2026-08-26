"""Lightweight domain and query intent detection for ecommerce support RAG."""

from enum import Enum
from typing import List, Optional, Set
import re


class QueryDomain(str, Enum):
    RETURNS = "returns"
    PRODUCT_CARE = "product_care"
    PRODUCT_CATALOG = "product_catalog"
    PRODUCT_RECOMMENDATION = "product_recommendation"
    PRODUCT_PRICE_COMPARISON = "product_price_comparison"
    PRODUCT_INFO = "product_info"
    INTERNATIONAL_SHIPPING = "international_shipping"
    DOMESTIC_SHIPPING = "domestic_shipping"
    WARRANTY = "warranty"
    DAMAGED_OR_WRONG = "damaged_or_wrong"
    FINAL_SALE = "final_sale"
    TRAILPLUS = "trailplus"
    ORDER_CHANGES = "order_changes"
    GIFT_CARDS_ADJUSTMENTS = "gift_cards_adjustments"
    SUPPORT_ESCALATION = "support_escalation"
    GENERAL = "general"


def detect_query_domains(query: str) -> List[QueryDomain]:
    """Detects likely query domains from user message using pattern matching and keyword analysis."""
    q = query.lower()
    domains: List[QueryDomain] = []

    # 1. Product Care / Cleaning (High specificity)
    if any(w in q for w in [
        "wash", "washing", "washed", "how to clean", "how should i clean", "how do i clean",
        "how should i wash", "how do i wash", "hand-wash", "dishwasher", "detergent",
        "spot clean", "air dry", "care guide", "cleaning", "clean the", "clean my", "clean a",
        "how to care", "how should i care", "care for this product", "care instructions"
    ]):
        domains.append(QueryDomain.PRODUCT_CARE)

    # 2. Gift Cards & Price Adjustments (High specificity)
    if any(w in q for w in ["gift card", "price adjustment", "price adjustments", "price match", "price drop", "went on sale"]):
        if QueryDomain.GIFT_CARDS_ADJUSTMENTS not in domains:
            domains.append(QueryDomain.GIFT_CARDS_ADJUSTMENTS)

    # 3. Product Price Comparison (Excludes shipping and price adjustments)
    is_shipping_or_adjustment = any(w in q for w in ["shipping", "ship", "deliver", "delivery", "adjustment", "adjustments", "gift card"])
    if not is_shipping_or_adjustment:
        if any(phrase in q for phrase in [
            "expensive product", "most expensive", "the expensive", "costs the most", "cost the most",
            "highest price", "highest-priced", "cheapest", "least expensive", "costs the least",
            "cost the least", "lowest price", "lowest-priced", "price comparison", "compare price",
            "compare prices", "which product is expensive", "which product is the expensive",
            "which product costs more", "which item is cheapest", "which item is most expensive"
        ]) or (("expensive" in q or "cheapest" in q or "cost most" in q or "price" in q) and any(w in q for w in ["product", "item", "which one", "which of", "sell", "buy"])):
            if QueryDomain.PRODUCT_PRICE_COMPARISON not in domains:
                domains.append(QueryDomain.PRODUCT_PRICE_COMPARISON)

    # 4. Product Recommendation
    if any(phrase in q for phrase in [
        "what product do you recommend", "what do you recommend", "which product do you recommend",
        "which product should i buy", "which one is best", "what product is best",
        "which product is best", "would you recommend", "what should i buy",
        "recommend a product", "recommend me", "suggest a product", "product recommendation",
        "best product", "recommendation for", "what to buy"
    ]):
        if QueryDomain.PRODUCT_RECOMMENDATION not in domains:
            domains.append(QueryDomain.PRODUCT_RECOMMENDATION)

    # 5. Product Catalog / Availability
    if any(phrase in q for phrase in [
        "what products can i buy", "what products are available", "what do you sell",
        "what products do you have", "show me your products", "what items can i purchase",
        "what products do you carry", "what products are in stock", "what are your products",
        "list your products", "see your products", "view your products", "product catalog",
        "products you sell", "items you sell", "what items do you sell", "what items can i buy",
        "what do you offer", "what items are available", "what can i buy"
    ]):
        if QueryDomain.PRODUCT_CATALOG not in domains:
            domains.append(QueryDomain.PRODUCT_CATALOG)

    # 6. Specific Product Info (e.g. Breeze Tumbler, Daypack, etc.)
    if any(p in q for p in ["breeze tumbler", "tumbler", "ridge daypack", "atlas weekender", "compression cube", "packing cubes"]):
        if not any(d in domains for d in [QueryDomain.PRODUCT_CARE, QueryDomain.PRODUCT_PRICE_COMPARISON]):
            if not any(w in q for w in ["warranty", "guarantee", "return", "refund", "ship"]):
                if QueryDomain.PRODUCT_INFO not in domains:
                    domains.append(QueryDomain.PRODUCT_INFO)

    # 7. Final Sale / Promotions
    if any(w in q for w in ["final sale", "final-sale", "clearance", "warehouse sale", "sample sale"]):
        if QueryDomain.FINAL_SALE not in domains:
            domains.append(QueryDomain.FINAL_SALE)

    # 8. Damaged / Defective / Wrong Items
    if any(w in q for w in [
        "arrived damaged", "damaged item", "received wrong", "wrong item", "defective item",
        "broken item", "flawed item", "damaged package", "damaged", "defective", "broken zipper"
    ]):
        if QueryDomain.DAMAGED_OR_WRONG not in domains:
            domains.append(QueryDomain.DAMAGED_OR_WRONG)

    # 9. Returns & Refunds
    if any(w in q for w in [
        "return", "returns", "returning", "returned", "send back", "sending back",
        "return policy", "return window", "return period", "accept returns",
        "take back", "refund", "refunds", "how long do i have to return",
        "can i return", "can we return", "send a product back", "send an item back"
    ]):
        if "canada" in q or "canadian" in q:
            if QueryDomain.INTERNATIONAL_SHIPPING not in domains:
                domains.append(QueryDomain.INTERNATIONAL_SHIPPING)
        elif "final sale" in q or "final-sale" in q:
            if QueryDomain.FINAL_SALE not in domains:
                domains.append(QueryDomain.FINAL_SALE)
        elif "trailplus" in q or "trail plus" in q:
            if QueryDomain.TRAILPLUS not in domains:
                domains.append(QueryDomain.TRAILPLUS)
        elif any(w in q for w in ["damaged", "broken", "wrong", "defective"]):
            if QueryDomain.DAMAGED_OR_WRONG not in domains:
                domains.append(QueryDomain.DAMAGED_OR_WRONG)
        else:
            if QueryDomain.RETURNS not in domains:
                domains.append(QueryDomain.RETURNS)

    # 10. Warranty & Guarantees
    is_shipping_delivery = any(w in q for w in ["deliver", "delivery", "ship", "shipping", "arrive", "tomorrow", "transit", "package"])
    if (
        any(w in q for w in [
            "warranty", "lifetime warranty", "workmanship",
            "how long is the warranty", "file a claim", "wear and tear", "2-year", "1-year",
            "covered by warranty", "covered under warranty", "warranty cover", "warranty period",
            "product guarantee", "lifetime guarantee"
        ])
        or ("guarantee" in q and not is_shipping_delivery)
        or (any(w in q for w in ["broken", "repair", "replace", "torn", "seam", "zipper"]) and any(w in q for w in ["bag", "backpack", "tumbler", "product", "item", "cubes"]) and not any(w in q for w in ["final sale", "final-sale", "arrived"]))
    ):
        if QueryDomain.WARRANTY not in domains:
            domains.append(QueryDomain.WARRANTY)

    # 11. International Shipping
    intl_location_tokens = [
        "international", "canada", "mexico", "germany", "japan", "uk", "united kingdom",
        "france", "australia", "europe", "outside us", "outside the us", "outside the united states",
        "outside of the us", "outside of the united states", "overseas", "abroad", "globally",
        "customs", "duties", "foreign", "another country",
    ]
    intl_action_tokens = [
        "ship", "shipping", "deliver", "delivery", "order", "send", "arrive", "country", "international",
        "outside", "abroad", "beyond", "cost", "fee", "rate", "how much",
    ]
    intl_directional = [
        "outside the us", "outside the united states", "outside of the us",
        "deliver outside", "ship outside", "ship abroad", "ship globally",
        "deliver abroad", "deliver globally", "ship internationally", "deliver internationally",
        "beyond the us", "beyond the united states", "international shipping", "international delivery",
    ]
    if (
        (any(w in q for w in intl_location_tokens) and any(w in q for w in intl_action_tokens))
        or any(phrase in q for phrase in intl_directional)
    ):
        if QueryDomain.INTERNATIONAL_SHIPPING not in domains:
            domains.append(QueryDomain.INTERNATIONAL_SHIPPING)

    # 12. Domestic Shipping & Delivery
    if (
        any(w in q for w in [
            "standard shipping", "expedited shipping", "transit time", "processing time",
            "shipping rate", "how long does shipping take", "how fast do you ship",
            "guarantee delivery", "delivery guaranteed", "guaranteed delivery", "guarantee it will arrive",
            "promise it will arrive", "arrive tomorrow", "definitely arrive", "next-day",
            "next day", "overnight", "delivery estimate", "delivery estimates", "delivery date",
            "shipping estimate", "shipping time", "delivery time", "shipping charge", "shipping fee",
            "free shipping", "contiguous", "alaska", "hawaii", "po box", "po boxes"
        ])
        or (any(w in q for w in ["ship", "shipping", "deliver", "delivery", "arrive"]) and any(w in q for w in ["guarantee", "guaranteed", "promise", "definitely", "tomorrow", "estimate", "estimated", "time", "days"]))
    ):
        if QueryDomain.DOMESTIC_SHIPPING not in domains and QueryDomain.INTERNATIONAL_SHIPPING not in domains:
            domains.append(QueryDomain.DOMESTIC_SHIPPING)

    # 13. TrailPlus Membership
    if any(w in q for w in ["trailplus", "trail plus", "membership", "member"]):
        if QueryDomain.TRAILPLUS not in domains:
            domains.append(QueryDomain.TRAILPLUS)

    # 14. Order Changes & Cancellations
    if any(w in q for w in ["cancel", "cancellation", "change address", "modify order", "30 minutes"]):
        if QueryDomain.ORDER_CHANGES not in domains:
            domains.append(QueryDomain.ORDER_CHANGES)

    if not domains:
        domains.append(QueryDomain.GENERAL)

    return domains
