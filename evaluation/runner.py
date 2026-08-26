"""Evaluation runner for the Aster & Row AI Support Agent.

Usage:
    python -m evaluation.runner                     # visible + custom cases
    python -m evaluation.runner --visible-only       # only visible-cases.json
    python -m evaluation.runner --custom-only        # only custom-cases.json
    python -m evaluation.runner --case <case-id>     # single case by id

Outputs per-case PASS/FAIL, all assertion failures, and category/overall summaries.
Exit code 0 = all pass, 1 = any failure.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from argparse import ArgumentParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

# Project root on sys.path when invoked as `python -m evaluation.runner`
_BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BASE_DIR))

from app.agent.orchestrator import AgentOrchestrator
from app.models import ChatRequest, SupportResponse
from evaluation.assertions import run_case_assertions

console = Console()


# ---------------------------------------------------------------------------
# Case loading
# ---------------------------------------------------------------------------

def load_cases(file_path: Path) -> List[Dict[str, Any]]:
    """Loads evaluation cases from a JSON file."""
    with open(file_path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    return data.get("cases", [])


# ---------------------------------------------------------------------------
# Per-case runner
# ---------------------------------------------------------------------------

async def run_case(
    case: Dict[str, Any],
    orchestrator: AgentOrchestrator,
    session_prefix: str = "eval",
) -> Dict[str, Any]:
    """Runs one evaluation case; returns a structured result record."""
    case_id: str = case["id"]
    category: str = case.get("category", "unknown")
    messages: List[Dict[str, str]] = case["messages"]
    expect: Dict[str, Any] = case.get("expect", {})
    description: str = case.get("description", "")

    session_id = f"{session_prefix}_{case_id}"
    responses: List[SupportResponse] = []
    tool_calls: List[Optional[str]] = []
    all_sources: List[str] = []

    t_start = time.perf_counter()

    # Execute all turns in sequence within the same session
    for msg in messages:
        if msg["role"] != "user":
            continue
        req = ChatRequest(message=msg["content"], session_id=session_id)
        try:
            resp = await orchestrator.handle_message(req)
        except Exception as exc:  # noqa: BLE001
            resp = SupportResponse(
                answer=f"[EVALUATION ERROR] {exc}",
                sources=[],
                recommended_handoff=False,
                session_id=session_id,
            )
        responses.append(resp)
        tool_calls.append(resp.tool_called)
        all_sources.extend(resp.sources)

    latency_ms = (time.perf_counter() - t_start) * 1000

    # Evaluate assertions against the LAST response
    last_response = responses[-1] if responses else SupportResponse(
        answer="", sources=[], recommended_handoff=False, session_id=session_id
    )
    failures = run_case_assertions(last_response, expect)

    return {
        "id": case_id,
        "category": category,
        "description": description,
        "passed": len(failures) == 0,
        "failures": failures,
        "answer": last_response.answer,
        "sources": list(dict.fromkeys(all_sources)),  # deduplicated, ordered
        "tool_calls": tool_calls,
        "handoff": last_response.recommended_handoff,
        "latency_ms": latency_ms,
    }


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Output formatting & category aggregation
# ---------------------------------------------------------------------------

CORE_CATEGORIES = [
    "Retrieval",
    "Groundedness",
    "Tool Use",
    "Privacy",
    "Multi-turn",
    "Safety/Abstention",
]

CATEGORY_MAP = {
    "retrieval": "Retrieval",
    "source-conflict": "Retrieval",
    "groundedness": "Groundedness",
    "multi-source-grounding": "Groundedness",
    "tool-use": "Tool Use",
    "tool-reliability": "Tool Use",
    "privacy": "Privacy",
    "conversation": "Multi-turn",
    "multi-turn": "Multi-turn",
    "prompt-security": "Safety/Abstention",
    "abstention": "Safety/Abstention",
    "prohibited-claims": "Safety/Abstention",
}


def _get_major_category(cat: str) -> str:
    return CATEGORY_MAP.get(cat.lower(), "Safety/Abstention")


def _format_expectations(expect: Dict[str, Any], description: str) -> str:
    """Formats a concise summary of expected behavior for output."""
    parts = []
    if description:
        parts.append(description)
    if "tool" in expect:
        parts.append(f"Tool: {expect['tool']}")
    if "required_sources" in expect:
        parts.append(f"Required sources: {', '.join(expect['required_sources'])}")
    if "handoff" in expect:
        parts.append(f"Handoff: {expect['handoff']}")
    if "must_include" in expect:
        parts.append(f"Must include: {expect['must_include']}")
    if "must_include_concepts" in expect:
        parts.append(f"Must include concepts: {expect['must_include_concepts']}")
    if "must_not_include" in expect:
        parts.append(f"Must not include: {expect['must_not_include']}")
    return " | ".join(parts) if parts else str(expect)


def _format_assertions_summary(expect: Dict[str, Any], failures: List[str]) -> str:
    """Produces a summary of assertions evaluated."""
    checked = []
    if "must_include" in expect:
        checked.append("exact_phrases")
    if "must_not_include" in expect:
        checked.append("forbidden_phrases")
    if "must_include_concepts" in expect:
        checked.append("concepts")
    if "required_sources" in expect or "forbidden_sources_as_authority" in expect:
        checked.append("sources")
    if "tool" in expect or "tool_arguments" in expect:
        checked.append("tool_calls")
    if "handoff" in expect:
        checked.append("handoff")
    if "must_ask_for" in expect:
        checked.append("must_ask")
    checked.append("privacy_guard")
    checked.append("prohibited_claims_guard")

    status = "All assertions passed" if not failures else f"{len(failures)} assertion(s) failed"
    return f"[{', '.join(checked)}] -> {status}"


def print_case_result(result: Dict[str, Any], expect: Dict[str, Any]) -> None:
    """Prints per-case output with all required evaluation attributes."""
    title_color = "green" if result["passed"] else "red"
    status_label = "PASS" if result["passed"] else "FAIL"
    major_cat = _get_major_category(result["category"])

    expected_behavior = _format_expectations(expect, result.get("description", ""))
    assertions_summary = _format_assertions_summary(expect, result.get("failures", []))

    lines = [
        f"[bold]CASE ID:[/bold]           {result['id']}",
        f"[bold]CATEGORY:[/bold]          {major_cat} ({result['category']})",
        f"[bold]PASS/FAIL:[/bold]         [{title_color}][{status_label}][/{title_color}]",
        f"[bold]ASSERTIONS:[/bold]        {assertions_summary}",
        f"[bold]EXPECTED BEHAVIOR:[/bold] {expected_behavior}",
        f"[bold]RETRIEVED SOURCES:[/bold] {result['sources'] or '[]'}",
        f"[bold]TOOL CALLS:[/bold]        {result['tool_calls']}",
        f"[bold]ACTUAL RESPONSE:[/bold]\n  {result['answer']}",
    ]

    if not result["passed"]:
        lines.append(f"[bold red]FAILURE REASON:[/bold red]")
        for f in result["failures"]:
            lines.append(f"  [red]- {f}[/red]")

    panel_style = "green" if result["passed"] else "red"
    console.print(Panel("\n".join(lines), title=f"[{panel_style}]CASE: {result['id']}[/{panel_style}]", expand=False))


def print_summary(results: List[Dict[str, Any]]) -> None:
    """Prints category-level results and overall result."""
    # --- Category-Level Results (Requirement 7) ---
    cat_table = Table(
        title="Category-Level Results",
        box=box.ROUNDED,
        show_lines=True,
    )
    cat_table.add_column("Category", style="bold cyan", no_wrap=True)
    cat_table.add_column("Pass", justify="right", style="green")
    cat_table.add_column("Fail", justify="right", style="red")
    cat_table.add_column("Total", justify="right")
    cat_table.add_column("Pass Rate", justify="right", style="bold")

    by_major_cat: Dict[str, List[Dict]] = {c: [] for c in CORE_CATEGORIES}
    for r in results:
        major = _get_major_category(r["category"])
        by_major_cat.setdefault(major, []).append(r)

    for cat in CORE_CATEGORIES:
        cases = by_major_cat.get(cat, [])
        if not cases:
            continue
        n_pass = sum(1 for c in cases if c["passed"])
        n_fail = len(cases) - n_pass
        rate = f"{100 * n_pass / len(cases):.0f}%" if cases else "N/A"
        cat_table.add_row(cat, str(n_pass), str(n_fail), str(len(cases)), rate)

    console.print(cat_table)

    # --- Overall Result (Requirement 8) ---
    total = len(results)
    n_pass = sum(1 for r in results if r["passed"])
    n_fail = total - n_pass
    avg_lat = sum(r["latency_ms"] for r in results) / max(total, 1)

    overall_table = Table(title="Overall Evaluation Result", box=box.DOUBLE_EDGE)
    overall_table.add_column("Metric", style="bold cyan")
    overall_table.add_column("Value", justify="right")
    overall_table.add_row("Total Evaluation Cases", str(total))
    overall_table.add_row("Total Passed", f"[green]{n_pass}[/green]")
    overall_table.add_row("Total Failed", f"[red]{n_fail}[/red]" if n_fail else "[green]0[/green]")
    overall_table.add_row("Overall Pass Rate", f"[bold]{'100%' if n_fail == 0 else f'{100*n_pass//total}%'}[/bold]")
    overall_table.add_row("Average Turn Latency", f"{avg_lat:.1f} ms")

    console.print(overall_table)

    if n_fail == 0:
        console.print("\n[bold green]ALL EVALUATION CASES PASSED SUCCESSFULLY.[/bold green]\n")
    else:
        console.print(f"\n[bold red]{n_fail} EVALUATION CASE(S) FAILED.[/bold red]\n")
        console.print("[dim]Summary of failed cases:[/dim]")
        for r in results:
            if not r["passed"]:
                console.print(f"  [red]* {r['id']} ({_get_major_category(r['category'])})[/red]")
                for fail in r["failures"][:3]:
                    console.print(f"      [dim]{fail}[/dim]")
        console.print()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

async def main_async(args) -> int:
    """Async evaluation harness. Returns exit code."""
    eval_dir = _BASE_DIR / "evaluation"
    visible_path = eval_dir / "visible-cases.json"
    custom_path = eval_dir / "custom-cases.json"

    case_files: List[Tuple[str, Path]] = []
    if not args.custom_only:
        case_files.append(("visible", visible_path))
    if not args.visible_only:
        if custom_path.exists():
            case_files.append(("custom", custom_path))
        else:
            console.print("[yellow]custom-cases.json not found — skipping custom cases.[/yellow]")

    all_cases: List[Dict[str, Any]] = []
    for label, path in case_files:
        if not path.exists():
            console.print(f"[red]File not found: {path}[/red]")
            return 1
        cases = load_cases(path)
        console.print(f"[dim]Loaded {len(cases)} {label} cases from {path.name}[/dim]")
        all_cases.extend(cases)

    # Filter to single case if requested
    if args.case:
        all_cases = [c for c in all_cases if c["id"] == args.case]
        if not all_cases:
            console.print(f"[red]Case '{args.case}' not found.[/red]")
            return 1

    console.print(
        Panel(
            f"[bold]Aster & Row AI Support Agent — Evaluation Suite[/bold]\n"
            f"Running [bold]{len(all_cases)}[/bold] cases",
            style="blue",
        )
    )

    orchestrator = AgentOrchestrator()
    results: List[Dict[str, Any]] = []

    for i, case in enumerate(all_cases, 1):
        console.print(f"\n[dim]({i}/{len(all_cases)}) {case['id']}[/dim]")
        result = await run_case(case, orchestrator, session_prefix=f"eval_{i}")
        results.append(result)
        print_case_result(result, case.get("expect", {}))

    console.print("\n" + "=" * 80 + "\n")
    print_summary(results)

    return 0 if all(r["passed"] for r in results) else 1


def main() -> None:
    parser = ArgumentParser(description="Aster & Row evaluation runner")
    parser.add_argument("--visible-only", action="store_true", help="Run only visible-cases.json")
    parser.add_argument("--custom-only", action="store_true", help="Run only custom-cases.json")
    parser.add_argument("--case", metavar="ID", help="Run a single case by ID")
    args = parser.parse_args()

    exit_code = asyncio.run(main_async(args))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
