"""Build the blast-radius footprint for each persisted tool output.

A tool output's *blast radius* is how far it propagated across later turns and
how much cumulative context budget it consumed while it sat there. In a linear
Claude Code session, a tool result produced at turn ``T`` stays in the
assistant's context window for every subsequent assistant turn (until the
session ends or context is compacted). Each of those turns pays the output's
token cost again, so the cumulative footprint grows with propagation depth.

The footprint is the load-bearing diagnostic: it tells you *which* outputs
are quietly eating your budget, before any replay decision is made.
"""

from __future__ import annotations

from dataclasses import dataclass

from .ingest import Session, estimate_tokens, tool_outputs


@dataclass
class ToolOutputFootprint:
    """How far one persisted tool output propagated and what it cost."""

    tool_call_id: str
    tool_name: str
    origin_turn: int
    propagated_turns: list[int]
    token_footprint: int  # cumulative tokens occupied across propagated turns
    per_turn_tokens: int  # tokens occupied in a single turn
    propagation_depth: int

    def as_dict(self) -> dict:
        return {
            "tool_call_id": self.tool_call_id,
            "tool_name": self.tool_name,
            "origin_turn": self.origin_turn,
            "propagated_turns": list(self.propagated_turns),
            "token_footprint": self.token_footprint,
            "per_turn_tokens": self.per_turn_tokens,
            "propagation_depth": self.propagation_depth,
        }


def build_footprints(session: Session) -> list[ToolOutputFootprint]:
    """Compute the blast-radius footprint for every persisted tool output.

    A compaction event (Claude Code's auto-compact / "summary") truncates the
    visible context tail: outputs produced before a compaction are treated as
    no longer sitting in context for turns after it, because the transcript the
    model actually sees has been replaced by a summary.
    """

    outputs = tool_outputs(session)
    # Compaction boundaries: message-bearing events flagged is_compaction plus
    # the standalone summary lines recorded by the ingester (real Claude Code
    # writes those without a message dict). Sorted for deterministic matching.
    compaction_indices = sorted(
        {e.index for e in session.events if e.is_compaction} | set(session.compaction_turns)
    )
    assistant_after = [e.index for e in session.events if e.role == "assistant"]

    footprints: list[ToolOutputFootprint] = []
    for result in outputs:
        use = session.tool_uses.get(result.tool_call_id)
        name = use.name if use else "unknown"
        per_turn = estimate_tokens(result.content)

        # Turns where this output still sat in the assistant's context window:
        # every assistant turn strictly after the result was produced, up to the
        # next compaction (exclusive) or the end of the session.
        upper = None
        for c in compaction_indices:
            if c > result.turn:
                upper = c
                break
        propagated = [
            t for t in assistant_after
            if t > result.turn and (upper is None or t < upper)
        ]
        depth = len(propagated)
        cumulative = per_turn * depth
        footprints.append(
            ToolOutputFootprint(
                tool_call_id=result.tool_call_id,
                tool_name=name,
                origin_turn=result.turn,
                propagated_turns=propagated,
                token_footprint=cumulative,
                per_turn_tokens=per_turn,
                propagation_depth=depth,
            )
        )
    return footprints


def rank_by_footprint(footprints: list[ToolOutputFootprint]) -> list[ToolOutputFootprint]:
    """Rank footprints largest cumulative cost first (ties broken by depth)."""

    return sorted(
        footprints,
        key=lambda f: (f.token_footprint, f.propagation_depth),
        reverse=True,
    )
