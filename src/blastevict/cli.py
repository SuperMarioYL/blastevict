"""blastevict CLI — ``blastevict analyze <session.jsonl>``."""

from __future__ import annotations

import os

import typer
from rich.console import Console

from . import __version__
from .ingest import Session, parse_session
from .replay import (
    AnthropicBackend,
    EvictionVerdict,
    ReplayBackend,
    ReplayConfig,
    pending_verdict,
    replay_candidate,
)
from .report import build_report, render
from .trace import ToolOutputFootprint, build_footprints, rank_by_footprint

app = typer.Typer(
    name="blastevict",
    help="Blast-radius-proven eviction for coding-agent context.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
err = Console(stderr=True)


def replay_top_candidates(
    session: Session,
    ranked: list[ToolOutputFootprint],
    top_k: int,
    backend: ReplayBackend,
    cfg: ReplayConfig,
    n_samples: int,
) -> dict[str, EvictionVerdict]:
    """Replay the top-K candidates with per-candidate error isolation.

    One failing replay (rate limit, API 400 on a hostile transcript) must not
    cost the user the whole report: that candidate gets an uncertain verdict
    with the failure reason recorded — never a safety claim — and the rest
    still replay.
    """

    verdicts: dict[str, EvictionVerdict] = {}
    with console.status(
        f"[green]Replaying top candidates (temp=0, N={n_samples})..."
    ):
        for fp in ranked[:top_k]:
            # BLE001 is deliberate: isolate ANY backend failure per candidate.
            try:
                verdicts[fp.tool_call_id] = replay_candidate(session, fp, backend, cfg)
            except Exception as exc:  # noqa: BLE001
                verdicts[fp.tool_call_id] = EvictionVerdict(
                    tool_call_id=fp.tool_call_id,
                    tool_name=fp.tool_name,
                    footprint=fp,
                    replay_samples=0,
                    action_overlap=0.0,
                    cross_sample_std=0.0,
                    verdict="uncertain",
                    determinism_note=(
                        f"replay failed: {type(exc).__name__}: {exc}; "
                        "no replay evidence — safety not proven"
                    ),
                    replayed=False,
                )
        for fp in ranked[top_k:]:
            verdicts[fp.tool_call_id] = pending_verdict(
                fp, "below top-K footprint threshold; not replayed"
            )
    return verdicts


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"blastevict {__version__}")
        raise typer.Exit()


@app.command()
def analyze(
    session_path: str = typer.Argument(..., help="Path to a Claude Code session JSONL."),
    top_k: int = typer.Option(5, "--top-k", help="Replay only the top-K footprint candidates."),
    n_samples: int = typer.Option(3, "--n-samples", help="Replay samples per candidate (temp=0)."),
    no_replay: bool = typer.Option(False, "--no-replay", help="Skip replay; footprint report only."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
    model: str = typer.Option(
        "", "--model", help="Replay model override (default: inferred from the session)."
    ),
) -> None:
    """Ingest a session, trace the blast radius, and replay-prove evictions."""

    if n_samples < 2:
        # With one sample pstdev is always 0.0: the variance gate is dead and a
        # single sample would yield a definitive verdict — false confidence.
        raise typer.BadParameter(
            "--n-samples must be >= 2: the variance gate needs at least two "
            "temp=0 samples to distinguish agreement from residual non-determinism."
        )

    if not os.path.isfile(session_path):
        err.print(f"[red]Not a file:[/red] {session_path}")
        raise typer.Exit(code=2)

    try:
        session = parse_session(session_path)
    except (OSError, UnicodeDecodeError) as exc:
        # The path exists but cannot be read as a UTF-8 session (a binary or
        # gzipped export, a permission problem): same clean contract as the
        # not-a-file branch above, never a traceback.
        err.print(f"[red]Cannot read session:[/red] {session_path} ({exc})")
        raise typer.Exit(code=2)

    if not session.events:
        # ingest tolerates a few corrupt lines inside a real transcript, but a
        # file with no message-bearing line is not a session at all. Reporting
        # it as a successful zero-output analysis would be a false pass.
        err.print(f"[red]No parseable session events:[/red] {session_path}")
        raise typer.Exit(code=2)

    footprints = build_footprints(session)
    if not footprints:
        err.print("[yellow]No persisted tool outputs found in this session.[/yellow]")
        raise typer.Exit(code=0)

    cfg = ReplayConfig(n_samples=n_samples, top_k=top_k, model=model)
    can_replay = (not no_replay) and bool(os.environ.get("ANTHROPIC_API_KEY"))
    # The one reason replay is not running. The report footer and every
    # pending row are both derived from it so they can never disagree.
    skip_reason = ""
    if not can_replay:
        skip_reason = "--no-replay" if no_replay else "ANTHROPIC_API_KEY not set"

    ranked = rank_by_footprint(footprints)
    backend = None

    if can_replay:
        tool_names = sorted(
            {use.name for use in session.tool_uses.values() if use.name and use.name != "unknown"}
        )
        try:
            backend = AnthropicBackend(tool_names=tool_names)
        except Exception as exc:  # noqa: BLE001 — any init failure degrades to no-replay
            err.print(f"[yellow]Replay unavailable:[/yellow] {exc}")
            can_replay = False
            skip_reason = (
                f"replay backend unavailable: {type(exc).__name__}: {exc}"
            )

    if can_replay:
        assert backend is not None
        verdicts = replay_top_candidates(
            session, ranked, top_k, backend, cfg, n_samples
        )
    else:
        verdicts = {}
        for fp in footprints:
            verdicts[fp.tool_call_id] = pending_verdict(
                fp, f"replay skipped ({skip_reason})"
            )

    report = build_report(
        session,
        footprints,
        verdicts=verdicts,
        replay_ran=can_replay,
        config=cfg,
        replay_skip_reason=skip_reason,
    )

    if json_output:
        console.print_json(report.to_json())
    else:
        render(report, console=console)


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the blastevict version and exit.",
    ),
) -> None:
    """blastevict — trace blast radius, replay-prove safe evictions."""


if __name__ == "__main__":
    app()
