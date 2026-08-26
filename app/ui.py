"""Minimal Customer-Facing Streamlit UI for Aster & Row AI Support Agent."""

import asyncio
from pathlib import Path
import sys
import uuid

# Ensure project root is in sys.path when running via streamlit run app/ui.py
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
from app.agent.orchestrator import AgentOrchestrator
from app.config import settings
from app.models import ChatRequest, SupportResponse
from app.observability.logger import set_debug_mode

# Page configuration
st.set_page_config(
    page_title="Aster & Row | AI Support Agent",
    page_icon="🛍️",
    layout="centered",
)


@st.cache_resource
def get_orchestrator() -> AgentOrchestrator:
    """Returns singleton AgentOrchestrator instance cached across Streamlit reruns."""
    return AgentOrchestrator()


def init_session_state() -> None:
    """Initializes Streamlit session state variables."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"web_{uuid.uuid4().hex[:8]}"
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "debug_traces" not in st.session_state:
        st.session_state.debug_traces = []


def render_sidebar(orchestrator: AgentOrchestrator) -> bool:
    """Renders sidebar controls and returns debug mode status."""
    st.sidebar.title("🛍️ Aster & Row Support")
    st.sidebar.caption("Reliable RAG & Order Assistance")
    st.sidebar.divider()

    st.sidebar.subheader("Session Management")
    st.sidebar.write(f"**Session ID:** `{st.session_state.session_id}`")

    col1, col2 = st.sidebar.columns(2)
    with col1:
        if st.button("➕ New Chat", use_container_width=True):
            # Clear orchestrator memory for previous session and start fresh
            orchestrator.memory.clear(st.session_state.session_id)
            st.session_state.session_id = f"web_{uuid.uuid4().hex[:8]}"
            st.session_state.messages = []
            st.session_state.debug_traces = []
            st.rerun()

    with col2:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.messages = []
            st.session_state.debug_traces = []
            orchestrator.memory.clear(st.session_state.session_id)
            st.rerun()

    st.sidebar.divider()
    st.sidebar.subheader("Developer Tools")
    debug_enabled = st.sidebar.checkbox(
        "🛠️ Debug Mode",
        value=settings.DEBUG,
        help="Display retrieved passages, tool arguments, intent classification, and structured traces",
    )
    if debug_enabled != settings.DEBUG:
        set_debug_mode(debug_enabled)

    st.sidebar.divider()
    st.sidebar.markdown(
        """
        **Example Queries:**
        - *What is the standard return window?*
        - *Where is ORD-1007 and when will it arrive?*
        - *Do you ship to Canada?*
        - *How should I clean the Breeze Tumbler?*
        - *I received a damaged final-sale item.*
        """
    )
    return debug_enabled


def display_assistant_response(res: SupportResponse, debug_mode: bool = False, trace: dict = None) -> None:
    """Renders formatted assistant response with citations, order badges, and handoffs."""
    # 1. Main answer text
    st.markdown(res.answer)

    # 2. Source Citations
    if res.sources:
        st.markdown("**Sources:**")
        for src in res.sources:
            st.markdown(f"- 📄 `{src}`")

    # 3. Tool execution indicator
    if res.tool_called:
        tool_args_str = f" `{res.tool_arguments}`" if res.tool_arguments else ""
        st.info(f"🔧 **Tool Invoked:** `{res.tool_called}`{tool_args_str}")

    # 4. Human support specialist handoff recommendation
    if res.recommended_handoff:
        reason_text = f" ({res.handoff_reason})" if res.handoff_reason else ""
        st.warning(
            f"👤 **Human Support Specialist Recommended**{reason_text}\n\n"
            "This request involves policy exceptions, damaged claim reviews, or carrier actions that require a human agent."
        )

    # 5. Debug Mode Trace Inspector
    if debug_mode and trace:
        with st.expander("🔍 Debug Trace & Observability", expanded=False):
            st.json(trace)


def main() -> None:
    """Main Streamlit app execution flow."""
    init_session_state()
    orchestrator = get_orchestrator()
    debug_mode = render_sidebar(orchestrator)

    st.title("Aster & Row Support Assistant")
    st.markdown(
        "Welcome to **Aster & Row** customer care. Ask about return policies, international shipping, "
        "product warranties, care instructions, or track your active order."
    )
    st.divider()

    # Render previous conversation history
    for idx, msg in enumerate(st.session_state.messages):
        role = msg["role"]
        with st.chat_message(role):
            if role == "user":
                st.markdown(msg["content"])
            else:
                trace_item = st.session_state.debug_traces[idx // 2] if idx // 2 < len(st.session_state.debug_traces) else None
                display_assistant_response(msg["response"], debug_mode=debug_mode, trace=trace_item)

    # Chat Input Box
    if prompt := st.chat_input("Type your question here... (e.g. 'Where is ORD-1007?')"):
        # Display user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Process agent response asynchronously
        with st.chat_message("assistant"):
            with st.spinner("Searching knowledge base & order records..."):
                chat_req = ChatRequest(
                    message=prompt,
                    session_id=st.session_state.session_id,
                )
                response: SupportResponse = asyncio.run(orchestrator.handle_message(chat_req))

                # Extract latest trace for debugging
                trace_debug = {
                    "session_id": st.session_state.session_id,
                    "user_message": prompt,
                    "sources": response.sources,
                    "tool_called": response.tool_called,
                    "tool_arguments": response.tool_arguments,
                    "recommended_handoff": response.recommended_handoff,
                    "handoff_reason": response.handoff_reason,
                    "final_answer": response.answer,
                }
                st.session_state.debug_traces.append(trace_debug)
                st.session_state.messages.append({"role": "assistant", "response": response})

                display_assistant_response(response, debug_mode=debug_mode, trace=trace_debug)


if __name__ == "__main__":
    main()
