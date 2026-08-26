"""Unit tests for Phase 4: Multi-turn conversation memory, session isolation, and entity tracking."""

from datetime import datetime, timedelta, timezone
from app.agent.memory import SessionMemory
from app.models import MessageRole


def test_session_isolation():
    """Verifies that separate sessions do not share history or active entities."""
    memory = SessionMemory()

    # Session 1: Order inquiry
    memory.add_message("session_1", MessageRole.USER, "Where is ORD-1007?")
    memory.add_message("session_1", MessageRole.ASSISTANT, "Order ORD-1007 is in transit with UPS.")

    # Session 2: Returns inquiry
    memory.add_message("session_2", MessageRole.USER, "Do you ship internationally?")
    memory.add_message("session_2", MessageRole.ASSISTANT, "We ship internationally only to Canada.")

    # Assert Session 1 isolation
    assert memory.get_active_order_id("session_1") == "ORD-1007"
    assert len(memory.get_history("session_1")) == 2

    # Assert Session 2 isolation
    assert memory.get_active_order_id("session_2") is None
    assert len(memory.get_history("session_2")) == 2
    assert "ORD-1007" not in memory.get_history("session_2")[0].content


def test_pronoun_and_order_followup():
    """Conversation B: 'Where is ORD-1007?' followed by 'When will it arrive?'"""
    memory = SessionMemory()
    session_id = "sess_b"

    # Turn 1
    memory.add_message(session_id, MessageRole.USER, "Where is ORD-1007?")
    memory.add_message(session_id, MessageRole.ASSISTANT, "ORD-1007 has shipped with UPS.")

    # Turn 2 query resolution
    ctx = memory.resolve_context(session_id, "When will it arrive?")

    assert ctx.is_followup is True
    assert ctx.active_order_id == "ORD-1007"
    assert "ORD-1007" in ctx.reformulated_query


def test_contextual_topic_followup_canada():
    """Conversation A: 'Do you ship internationally?' followed by 'What about Canada?'"""
    memory = SessionMemory()
    session_id = "sess_a"

    # Turn 1
    memory.add_message(session_id, MessageRole.USER, "Do you ship internationally?")
    memory.add_message(session_id, MessageRole.ASSISTANT, "Aster & Row ships internationally to Canada only.")

    # Turn 2 query resolution
    ctx = memory.resolve_context(session_id, "What about Canada, and how long does it take?")

    assert ctx.is_followup is True
    assert ctx.active_topic == "international_shipping"
    assert "international shipping" in ctx.reformulated_query.lower()


def test_policy_exception_followup():
    """Conversation C: Policy question followed by a narrower question about an exception."""
    memory = SessionMemory()
    session_id = "sess_c"

    # Turn 1
    memory.add_message(session_id, MessageRole.USER, "What is your standard return policy?")
    memory.add_message(session_id, MessageRole.ASSISTANT, "You have 30 calendar days to return unused items.")

    # Turn 2
    ctx = memory.resolve_context(session_id, "What about final sale items?")

    assert ctx.is_followup is True
    assert ctx.active_topic == "returns_policy"
    assert "returns policy" in ctx.reformulated_query.lower()


def test_unrelated_topic_change():
    """Tests topic switching without polluting subsequent unrelated questions."""
    memory = SessionMemory()
    session_id = "sess_switch"

    # Turn 1: Order inquiry
    memory.add_message(session_id, MessageRole.USER, "Where is ORD-1007?")
    memory.add_message(session_id, MessageRole.ASSISTANT, "ORD-1007 is in transit.")

    # Turn 2: Unrelated product care question
    ctx = memory.resolve_context(session_id, "Can I put the Breeze Tumbler in the dishwasher?")

    # Should detect product care topic and not force ORD-1007 into dishwasher query
    assert "breeze tumbler" in ctx.reformulated_query.lower()
    assert "dishwasher" in ctx.reformulated_query.lower()
    assert "ORD-1007" not in ctx.reformulated_query


def test_sliding_window_pruning():
    """Tests that conversation history trims older turns beyond max_turns."""
    max_turns = 4
    memory = SessionMemory(max_turns=max_turns)
    session_id = "sess_prune"

    for i in range(10):
        memory.add_message(session_id, MessageRole.USER, f"User message {i}")
        memory.add_message(session_id, MessageRole.ASSISTANT, f"Assistant response {i}")

    history = memory.get_history(session_id)
    # Total messages should be capped at max_turns * 2 (8 messages)
    assert len(history) == max_turns * 2
    assert history[0].content == "User message 6"
    assert history[-1].content == "Assistant response 9"


def test_session_cleanup_and_ttl():
    """Tests session TTL expiration and manual session clearing."""
    memory = SessionMemory(session_ttl_seconds=100)
    session_id = "sess_expire"

    memory.add_message(session_id, MessageRole.USER, "Hello")
    assert len(memory.get_history(session_id)) == 1

    # Simulate past timestamp
    session = memory.get_or_create_session(session_id)
    session.last_active_at = datetime.now(timezone.utc) - timedelta(seconds=200)

    # Cleanup should remove expired session
    removed = memory.cleanup_expired_sessions()
    assert removed == 1
    assert len(memory.get_history(session_id)) == 0

    # Test manual clear
    memory.add_message("sess_manual", MessageRole.USER, "Testing manual clear")
    assert len(memory.get_history("sess_manual")) == 1
    memory.clear("sess_manual")
    assert len(memory.get_history("sess_manual")) == 0
