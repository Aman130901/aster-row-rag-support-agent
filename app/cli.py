"""Command-Line Interface (CLI) for Aster & Row AI Support Agent."""

import argparse
import asyncio
from pathlib import Path
import sys
from typing import Optional

# Ensure project root is in sys.path when running CLI
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.agent.orchestrator import AgentOrchestrator
from app.config import settings
from app.models import ChatRequest
from app.observability.logger import set_debug_mode


async def run_single_query(orchestrator: AgentOrchestrator, message: str, session_id: str = "cli_session") -> None:
    """Executes a single user message and prints the result."""
    req = ChatRequest(message=message, session_id=session_id)
    res = await orchestrator.handle_message(req)

    print("\n" + "=" * 60)
    print(f"USER: {message}")
    print("-" * 60)
    print(f"AGENT:\n{res.answer}")
    if res.sources:
        print(f"\nSOURCES: {', '.join(res.sources)}")
    if res.tool_called:
        print(f"TOOL CALLED: {res.tool_called} (args: {res.tool_arguments or {}})")
    if res.recommended_handoff:
        print(f"HUMAN HANDOFF RECOMMENDED: Yes ({res.handoff_reason or 'specialist assistance needed'})")
    print("=" * 60 + "\n")


async def run_interactive_repl(orchestrator: AgentOrchestrator, session_id: str = "cli_interactive") -> None:
    """Runs an interactive conversational terminal session."""
    print("=" * 60)
    print("Aster & Row Support Agent - Interactive Terminal")
    print("Type your message and press Enter. Type 'exit' or 'quit' to end.")
    print("=" * 60)

    while True:
        try:
            user_input = input("\nYou: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q"):
                print("Exiting support session. Goodbye!")
                break

            req = ChatRequest(message=user_input, session_id=session_id)
            res = await orchestrator.handle_message(req)

            print(f"\nAgent: {res.answer}")
            if res.sources:
                print(f"  [Sources: {', '.join(res.sources)}]")
            if res.recommended_handoff:
                print("  [Recommended: Human Support Specialist Handoff]")

        except (KeyboardInterrupt, EOFError):
            print("\nSession interrupted. Goodbye!")
            break


def main() -> None:
    """Main CLI entrypoint."""
    parser = argparse.ArgumentParser(
        prog="python -m app.cli",
        description="Aster & Row AI Support Agent CLI",
    )
    parser.add_argument(
        "--message", "-m",
        type=str,
        default=None,
        help="Single message to execute and print output",
    )
    parser.add_argument(
        "--session-id", "-s",
        type=str,
        default="cli_session",
        help="Session ID for conversation memory",
    )
    parser.add_argument(
        "--debug", "-d",
        action="store_true",
        help="Enable structured JSON debug logging (can also set DEBUG=true env var)",
    )

    args = parser.parse_args()

    if args.debug:
        set_debug_mode(True)

    orchestrator = AgentOrchestrator()

    if args.message:
        asyncio.run(run_single_query(orchestrator, args.message, session_id=args.session_id))
    else:
        asyncio.run(run_interactive_repl(orchestrator, session_id=args.session_id))


if __name__ == "__main__":
    main()
