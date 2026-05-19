"""
researchpilot/main.py
──────────────────────
Application entrypoint.

Usage:
    python main.py                    # Start the FastAPI server
    python main.py --query "..."      # Run pipeline from CLI
"""

from __future__ import annotations

import argparse
import sys

import uvicorn

from core.config import settings
from core.logger import log


def run_server() -> None:
    log.info(f"Starting ResearchPilot on {settings.app_host}:{settings.app_port}")
    uvicorn.run(
        "api.app:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.app_reload,
        log_level=settings.log_level.lower(),
    )


def run_cli(query: str, language: str) -> None:
    """Run the pipeline from the command line and print results."""
    from rich.console import Console
    from rich.panel import Panel
    from rich.progress import track
    from rich.table import Table

    from services.pipeline import ResearchPipeline

    console = Console()
    console.print(Panel(f"[bold cyan]ResearchPilot CLI[/bold cyan]\nQuery: {query}", expand=False))

    pipeline = ResearchPipeline()

    with console.status("[bold green]Running pipeline…[/bold green]"):
        result = pipeline.run(query, language)

    # Summary table
    table = Table(title="Pipeline Summary", show_header=True)
    table.add_column("Stage", style="cyan")
    table.add_column("Status", style="green")
    table.add_column("Details")

    for log_entry in result.agent_logs:
        table.add_row(
            log_entry.agent,
            log_entry.status,
            log_entry.message,
        )
    console.print(table)

    if result.literature_review:
        console.print(Panel(
            result.literature_review.abstract,
            title="[bold]Literature Review Abstract[/bold]",
        ))

    if result.gap_analysis and result.gap_analysis.gaps:
        console.print("\n[bold yellow]Top Research Gaps:[/bold yellow]")
        for i, gap in enumerate(result.gap_analysis.gaps[:3], 1):
            console.print(f"  {i}. [bold]{gap.title}[/bold] (priority={gap.priority})")
            console.print(f"     {gap.description[:200]}")

    if result.reflection:
        console.print(
            f"\n[dim]Reflection: {result.reflection.total_rounds} rounds, "
            f"converged={result.reflection.converged}[/dim]"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="ResearchPilot — Multi-Agent Research Assistant")
    parser.add_argument("--query", "-q", type=str, help="Research query (CLI mode)")
    parser.add_argument("--language", "-l", type=str, default="en", choices=["en", "bn"])
    parser.add_argument("--server", "-s", action="store_true", help="Start API server")
    args = parser.parse_args()

    if args.query:
        run_cli(args.query, args.language)
    elif args.server or len(sys.argv) == 1:
        run_server()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
