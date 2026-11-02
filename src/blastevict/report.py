"""Format the ranked eviction report.

The report is the product surface: a ranked table of every persisted tool
output with its blast-radius footprint and, where replay ran, a
replay-proven verdict. The determinism mechanism is printed in the report so
the basis of every verdict is auditable, not asserted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from . import __version__
from .ingest import Session
from .replay import VERDICTS, EvictionVerdict, ReplayConfig
from .trace import ToolOutputFootprint, rank_by_footprint

VERDICT_STYLE = {
    "safe-to-evict": "[bold green]safe-to-evict[/]",
    "load-bearing": "[bold red]load-bearing[/]",
    "uncertain": "[bold yellow]uncertain[/]",
    "pending": "[dim]pending[/]",
    "not-replayed": "[dim]not-replayed[/]",
}


@dataclass
class ReportRow:
    rank: int
    footprint: ToolOutputFootprint
    verdict: EvictionVerdict | None = None


@dataclass
class Report:
    source: str
    event_count: int
    tool_output_count: int
    rows: list[ReportRow] = field(default_factory=list)
    replay_ran: bool = False
    config: ReplayConfig | None = None
    determinism_note: str = ""

    def to_dict(self) -> dict:
        return {
            "version": __version__,
            "source": self.source,
            "event_count": self.event_count,
            "tool_output_count": self.tool_output_count,
            "replay_ran": self.replay_ran,
            "config": _config_dict(self.config),
            "determinism_note": self.determinism_note,
            "rows": [
                {
                    "rank": r.rank,
                    "footprint": r.footprint.as_dict(),
                    "verdict": r.verdict.as_dict() if r.verdict else None,
                }
                for r in self.rows
            ],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)


def _config_dict(cfg: ReplayConfig | None) -> dict | None:
    if cfg is None:
        return None
    return {
        "n_samples": cfg.n_samples,
        "top_k": cfg.top_k,
        "safe_threshold": cfg.safe_threshold,
        "load_threshold": cfg.load_threshold,
        "variance_threshold": cfg.variance_threshold,
    }


def build_report(
    session: Session,
    footprints: list[ToolOutputFootprint],
    verdicts: dict[str, EvictionVerdict] | None = None,
    replay_ran: bool = False,
    config: ReplayConfig | None = None,
    replay_skip_reason: str = "",
) -> Report:
    verdicts = verdicts or {}
    ranked = rank_by_footprint(footprints)
    rows = [
        ReportRow(rank=i + 1, footprint=f, verdict=verdicts.get(f.tool_call_id))
        for i, f in enumerate(ranked)
    ]
    return Report(
        source=session.source,
        event_count=len(session.events),
        tool_output_count=len(footprints),
        rows=rows,
        replay_ran=replay_ran,
        config=config,
        determinism_note=_determinism_note(replay_ran, config, replay_skip_reason),
    )


def _determinism_note(
    replay_ran: bool, cfg: ReplayConfig | None, skip_reason: str = ""
) -> str:
    if not replay_ran or cfg is None:
        # `skip_reason` is the caller's single source of truth for why replay
        # did not run (--no-replay, a missing key, an unusable backend); the
        # fallback only covers a direct build_report() call.
        reason = skip_reason or "ANTHROPIC_API_KEY not set"
        return (
            f"replay not run ({reason}): footprints are exact; "
            "verdicts are pending, not replay-proven."
        )
    return (
        f"replay: temp=0, N={cfg.n_samples} samples, action-distribution Jaccard; "
        f"safe>= {cfg.safe_threshold}, load<= {cfg.load_threshold}, "
        f"uncertain when cross-sample std> {cfg.variance_threshold}."
    )


def render(report: Report, *, console=None) -> None:
    """Render the ranked eviction report to a rich console."""

    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    console = console or Console()

    console.print(
        Panel.fit(
            f"[bold]blastevict[/bold] v{__version__}\n"
            f"[dim]{report.source}[/dim]\n"
            f"{report.event_count} events · {report.tool_output_count} persisted tool outputs",
            border_style="green",
        )
    )

    table = Table(title="Blast-radius eviction report", show_lines=False)
    table.add_column("#", justify="right", style="dim", no_wrap=True)
    table.add_column("tool", style="cyan", no_wrap=True)
    table.add_column("origin", justify="right")
    table.add_column("depth", justify="right")
    table.add_column("tok/turn", justify="right")
    table.add_column("footprint", justify="right", style="bold")
    table.add_column("overlap", justify="right")
    table.add_column("verdict")

    for row in report.rows:
        f = row.footprint
        v = row.verdict
        verdict_label = "—"
        if v is not None:
            verdict_label = VERDICT_STYLE.get(v.verdict, v.verdict)
        overlap = f"{v.action_overlap:.2f}" if v and v.replayed else "—"
        table.add_row(
            str(row.rank),
            f.tool_name,
            str(f.origin_turn),
            str(f.propagation_depth),
            str(f.per_turn_tokens),
            str(f.token_footprint),
            overlap,
            verdict_label,
        )
    console.print(table)

    counts = _verdict_counts(report)
    total = sum(f.token_footprint for f in (r.footprint for r in report.rows))
    console.print(
        f"\n[bold]Cumulative footprint:[/bold] {total} token-turns across "
        f"{report.tool_output_count} outputs."
    )
    parts = []
    for key in (*VERDICTS, "pending", "not-replayed"):
        if counts.get(key):
            parts.append(f"{counts[key]} {key}")
    if parts:
        console.print("[bold]Verdicts:[/bold] " + " · ".join(parts) + ".")
    console.print(f"\n[dim]{report.determinism_note}[/dim]")


def _verdict_counts(report: Report) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in report.rows:
        if row.verdict is None:
            counts["not-replayed"] = counts.get("not-replayed", 0) + 1
        else:
            counts[row.verdict.verdict] = counts.get(row.verdict.verdict, 0) + 1
    return counts
