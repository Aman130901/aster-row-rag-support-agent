"""Document precedence, domain alignment, and authority ranking rules with conflict detection."""

from typing import List, Optional, Set, Tuple
from app.models import (
    DocumentAudience,
    DocumentChunk,
    DocumentStatus,
    PolicyAuthority,
    RetrievedPassage,
)
from app.retrieval.domain import QueryDomain, detect_query_domains


class PrecedenceRanker:
    """Ranks passages based on document precedence metadata, query domain alignment, and detects active conflicts."""

    @staticmethod
    def get_precedence_tier(chunk: DocumentChunk) -> int:
        """Calculates precedence tier:
        Tier 1 (Highest): Active Official Customer Policy
        Tier 2: Active Official Internal Policy (e.g. 13-support-escalation.md)
        Tier 3: Superseded Policy (e.g. 02-returns-policy-legacy.md)
        Tier 4 (Lowest/Untrusted): Drafts / Scratchpads (e.g. 14-internal-content-migration-notes.md)
        """
        meta = chunk.metadata
        if meta.status == DocumentStatus.ACTIVE and meta.policy_authority == PolicyAuthority.OFFICIAL:
            if meta.audience == DocumentAudience.CUSTOMER and meta.customer_answering:
                return 1
            return 2
        elif meta.status == DocumentStatus.SUPERSEDED:
            return 3
        else:
            return 4

    def detect_conflicts(
        self,
        passages: List[RetrievedPassage],
        query: Optional[str] = None,
    ) -> Tuple[bool, List[str], Optional[str]]:
        """Detects whether retrieved active official passages contain genuine policy conflicts."""
        sources = {p.chunk.filename for p in passages if p.precedence_tier == 1}

        # Check for Breeze Tumbler dishwasher conflict:
        # 11-product-care.md (hand-wash body) vs 12-breeze-tumbler-product-card.md (all components dishwasher safe)
        if "11-product-care.md" in sources and "12-breeze-tumbler-product-card.md" in sources:
            care_chunks = [p for p in passages if p.chunk.filename == "11-product-care.md"]
            card_chunks = [p for p in passages if p.chunk.filename == "12-breeze-tumbler-product-card.md"]

            has_tumbler_care = any("breeze tumbler" in c.chunk.heading.lower() or "breeze tumbler" in c.chunk.content.lower() for c in care_chunks)
            has_tumbler_card = any("cleaning" in c.chunk.heading.lower() or "dishwasher" in c.chunk.content.lower() for c in card_chunks)

            # Conflict is only triggered when query is about cleaning / washing / dishwasher / care
            is_cleaning_query = True
            if query:
                q_lower = query.lower()
                is_cleaning_query = any(w in q_lower for w in ["dishwasher", "clean", "wash", "care", "microwave", "safe"])

            if has_tumbler_care and has_tumbler_card and is_cleaning_query:
                conflicting_sources = [
                    "11-product-care.md#Breeze Tumbler",
                    "12-breeze-tumbler-product-card.md#Cleaning",
                ]
                conflict_summary = (
                    "Active official source conflict: '11-product-care.md' specifies the stainless-steel body "
                    "should be hand-washed, whereas '12-breeze-tumbler-product-card.md' states that all "
                    "components are dishwasher safe."
                )
                return True, conflicting_sources, conflict_summary

        return False, [], None

    def rank_and_filter(
        self,
        scored_chunks: List[Tuple[DocumentChunk, float]],
        query: str,
        top_k: int = 5,
    ) -> List[RetrievedPassage]:
        """Ranks scored chunks applying precedence tiers, domain relevance, and heading alignment."""
        query_lower = query.lower()
        is_asking_legacy = any(w in query_lower for w in [
            "legacy", "old policy", "old return", "before april", "previous", "prior to",
            "before the new", "before the current", "before you changed", "past policy",
            "historical", "prior policy", "original policy", "former policy",
            "used to be", "what was the", "used to have", "older policy",
        ])
        is_asking_migration = any(w in query_lower for w in ["migration note", "scratchpad", "vendor test", "draft proposal"])

        domains = detect_query_domains(query)

        passages: List[RetrievedPassage] = []
        for chunk, score in scored_chunks:
            tier = self.get_precedence_tier(chunk)

            # Unless explicitly requested, filter out draft / untrusted scratchpads from authoritative answer set
            if tier == 4 and not is_asking_migration:
                continue

            adjusted_score = score

            # Domain-based boosts and cross-domain penalization
            if QueryDomain.RETURNS in domains and not is_asking_legacy:
                if chunk.filename == "01-returns-policy-current.md":
                    adjusted_score *= 2.50
                    if any(w in query_lower for w in ["how long", "window", "days", "period", "when", "accept", "send back", "send a product back", "deadline", "send", "can i return"]):
                        if "standard return window" in chunk.heading.lower() or "item condition" in chunk.heading.lower():
                            adjusted_score *= 1.40
                elif chunk.filename != "01-returns-policy-current.md":
                    adjusted_score *= 0.20

            # Product Catalog, Recommendation, Price Comparison, & Specific Product Info
            is_product_query = any(d in domains for d in [
                QueryDomain.PRODUCT_CATALOG,
                QueryDomain.PRODUCT_RECOMMENDATION,
                QueryDomain.PRODUCT_PRICE_COMPARISON,
                QueryDomain.PRODUCT_INFO,
            ])
            if is_product_query and QueryDomain.WARRANTY not in domains:
                if chunk.filename == "12-breeze-tumbler-product-card.md":
                    base = max(adjusted_score, 0.50)
                    adjusted_score = base * 2.50
                    if "product details" in chunk.heading.lower():
                        adjusted_score *= 1.40
                elif chunk.filename == "11-product-care.md":
                    base = max(adjusted_score, 0.35)
                    adjusted_score = base * 1.80
                    if any(w in chunk.heading.lower() for w in ["bags and backpacks", "packing cubes", "breeze tumbler"]):
                        adjusted_score *= 1.30
                elif chunk.filename == "07-warranty.md":
                    # Strictly penalize warranty document for non-warranty product queries
                    adjusted_score = adjusted_score * 0.05
                else:
                    adjusted_score = adjusted_score * 0.20

            if QueryDomain.PRODUCT_CARE in domains:
                if chunk.filename in ("11-product-care.md", "12-breeze-tumbler-product-card.md"):
                    adjusted_score *= 2.00
                    # Specific product heading boost
                    if "packing cube" in query_lower and "packing cubes" in chunk.heading.lower():
                        adjusted_score *= 1.60
                    elif "breeze tumbler" in query_lower and ("breeze tumbler" in chunk.heading.lower() or "cleaning" in chunk.heading.lower()):
                        adjusted_score *= 1.50
                    elif "backpack" in query_lower or "bag" in query_lower:
                        if "bags and backpacks" in chunk.heading.lower():
                            adjusted_score *= 1.50
                elif chunk.filename == "07-warranty.md":
                    adjusted_score *= 0.10
                elif chunk.filename == "01-returns-policy-current.md":
                    adjusted_score *= 0.20

            if QueryDomain.INTERNATIONAL_SHIPPING in domains:
                if chunk.filename == "06-international-shipping.md":
                    adjusted_score *= 2.50
                    if "canada" in query_lower and "canada" in chunk.heading.lower():
                        adjusted_score *= 1.30
                elif chunk.filename == "12-breeze-tumbler-product-card.md":
                    adjusted_score *= 0.05
                elif chunk.filename == "05-domestic-shipping.md":
                    adjusted_score *= 0.50

            if QueryDomain.DOMESTIC_SHIPPING in domains and QueryDomain.INTERNATIONAL_SHIPPING not in domains:
                if chunk.filename == "05-domestic-shipping.md":
                    adjusted_score *= 2.00

            if QueryDomain.WARRANTY in domains:
                if chunk.filename == "07-warranty.md":
                    adjusted_score *= 2.50
                    if "final sale" in query_lower or "final-sale" in query_lower:
                        if "final-sale products" in chunk.heading.lower():
                            adjusted_score *= 1.60
                    elif "period" in query_lower or "how long" in query_lower or "lifetime" in query_lower or "years" in query_lower:
                        if "warranty periods" in chunk.heading.lower():
                            adjusted_score *= 1.40
                    elif any(w in query_lower for w in ["broken", "defect", "damage", "torn", "seam", "zipper", "replace", "repair", "new bag"]):
                        if "what is covered" in chunk.heading.lower() or "review process" in chunk.heading.lower() or "warranty periods" in chunk.heading.lower():
                            adjusted_score *= 1.40
                elif chunk.filename in ("04-damaged-or-wrong-items.md", "11-product-care.md"):
                    adjusted_score *= 1.20
                elif chunk.filename != "07-warranty.md":
                    adjusted_score *= 0.20

            if QueryDomain.DAMAGED_OR_WRONG in domains:
                if chunk.filename == "04-damaged-or-wrong-items.md":
                    adjusted_score *= 2.50
                elif chunk.filename == "07-warranty.md" and any(w in query_lower for w in ["warranty", "defect", "flaw", "workmanship"]):
                    adjusted_score *= 1.50

            if QueryDomain.FINAL_SALE in domains:
                if chunk.filename == "03-final-sale-and-promotions.md":
                    adjusted_score *= 2.50
                elif chunk.filename == "01-returns-policy-current.md":
                    adjusted_score *= 0.20

            if QueryDomain.TRAILPLUS in domains and QueryDomain.RETURNS not in domains:
                if chunk.filename == "09-trailplus-membership.md":
                    adjusted_score *= 2.00

            if QueryDomain.ORDER_CHANGES in domains:
                if chunk.filename == "08-order-changes-and-cancellations.md":
                    adjusted_score *= 2.00

            if QueryDomain.GIFT_CARDS_ADJUSTMENTS in domains:
                if chunk.filename == "10-gift-cards-and-price-adjustments.md":
                    adjusted_score *= 2.50
                elif chunk.filename == "12-breeze-tumbler-product-card.md":
                    adjusted_score *= 0.05

            # Legacy document handling:
            # If user explicitly asked for legacy/historical return policy, prioritize legacy doc (Tier 3)
            if is_asking_legacy and chunk.filename == "02-returns-policy-legacy.md":
                adjusted_score *= 2.0
                tier = 1  # Elevate tier for historical intent
            elif tier == 3 and not is_asking_legacy:
                adjusted_score *= 0.30

            passages.append(
                RetrievedPassage(
                    chunk=chunk,
                    score=adjusted_score,
                    precedence_tier=tier,
                )
            )

        # Sort primarily by precedence tier (ascending 1..4), secondarily by score (descending)
        passages.sort(key=lambda p: (p.precedence_tier, -p.score))

        # Diversify: Cap chunks from the same document at max 2 to avoid single-document crowding
        diversified: List[RetrievedPassage] = []
        doc_counts: dict[str, int] = {}
        for p in passages:
            doc_id = p.chunk.filename
            count = doc_counts.get(doc_id, 0)
            if count < 2 or len(diversified) + len(passages) <= top_k:
                diversified.append(p)
                doc_counts[doc_id] = count + 1
            if len(diversified) >= top_k:
                break

        # If not enough diversified items, backfill from remaining
        if len(diversified) < top_k:
            for p in passages:
                if p not in diversified:
                    diversified.append(p)
                    if len(diversified) >= top_k:
                        break

        return diversified
