"""blastevict CLI — ``blastevict analyze <session.jsonl>``."""

from __future__ import annotations

import os
import sys

import typer
from rich.console import Console

from .ingest import parse_session
from .replay import (
    AnthropicBackend,
    EvictionVerdict,
    ReplayConfig,
    pending_verdict,
    replay_candidate,
)
from .report import build_report, render
from .trace import build_footprints, rank_by_footprint

app = typer.Typer(
    name="blastevict",
    help="Blast-radius-proven eviction for coding-agent context.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
err = Console(stderr=True)


@app.command()
def analyze(
    session_path: str = typer.Argument(..., help="Path to a Claude Code session JSONL."),
    top_k: int = typer.Option(5, "--top-k", help="Replay only the top-K footprint candidates."),
    n_samples: int = typer.Option(3, "--n-samples", help="Replay samples per candidate (temp=0)."),
    no_replay: bool = typer.Option(False, "--no-replay", help="Skip replay; footprint report only."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
) -> None:
    """Ingest a session, trace the blast radius, and replay-prove evictions."""

    if not os.path.isfile(session_path):
        err.print(f"[red]Not a file:[/red] {session_path}")
        raise typer.Exit(code=2)

    session = parse_session(session_path)
    footprints = build_footprints(session)
    if not footprints:
        err.print("[yellow]No persisted tool outputs found in this session.[/yellow]")
        raise typer.Exit(code=0)

    cfg = ReplayConfig(n_samples=n_samples, top_k=top_k)
    can_replay = (not no_replay) and bool(os.environ.get("ANTHROPIC_API_KEY"))
    verdicts: dict[str, EvictionVerdict] = {}

    ranked = rank_by_footprint(footprints)
    top_ids = {f.tool_call_id for f in ranked[:top_k]}

    if can_replay:
        try:
            backend = AnthropicBackend()
        except RuntimeError as exc:
            err.print(f"[yellow]Replay unavailable:[/yellow] {exc}")
            can_replay = False

    if can_replay:
        with console.status("[green]Replaying top candidates (temp=0, N={n})...".format(n=n_samples)):
            for fp in ranked[:top_k]:
                verdicts[fp.tool_call_id] = replay_candidate(session, fp, backend, cfg)
        for fp in ranked[top_k:]:
            verdicts[fp.tool_call_id] = pending_verdict(
                fp, "below top-K footprint threshold; not replayed"
            )
    else:
        reason = (
            "replay skipped (--no-replay)"
            if no_replay
            else "replay skipped (ANTHROPIC_API_KEY not set)"
        )
        for fp in footprints:
            verdicts[fp.tool_call_id] = pending_verdict(fp, reason)

    report = build_report(
        session,
        footprints,
        verdicts=verdicts,
        replay_ran=can_replay,
        config=cfg,
    )

    if json_output:
        console.print_json(report.to_json())
    else:
        render(report, console=console)


@app.callback()
def main() -> None:
    """blastevict — trace blast radius, replay-prove safe evictions."""


if __name__ == "__main__":
    app()
