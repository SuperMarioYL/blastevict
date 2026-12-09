"""Replay-proven eviction verdicts.

For each eviction candidate, blastevict re-runs the assistant's next decision
with that tool output removed from context (temperature=0, N samples) and
compares the resulting action distribution to the original. A tool output is
*safe-to-evict* only when the replayed actions still match the original under
ablation; *load-bearing* when removing it diverges the decision; *uncertain*
when the samples themselves disagree — because even temperature=0 has residual
non-determinism on frontier models, high cross-sample variance never produces a
false SAFE-TO-EVICT.

Eviction removes the tool_use + tool_result pair together: the Anthropic
messages API requires every tool_use to be followed by a tool_result, so the
candidate's call and its output are ablated as a unit (leave-one-out replay).
"""

from __future__ import annotations

import inspect
import os
import statistics
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Protocol

from .ingest import Session
from .trace import ToolOutputFootprint

# Verdict thresholds — stated explicitly so the report can show the basis.
SAFE_THRESHOLD = 0.67  # mean Jaccard >= this  -> safe-to-evict
LOAD_THRESHOLD = 0.34  # mean Jaccard <= this  -> load-bearing
VARIANCE_THRESHOLD = 0.15  # stdev of per-sample overlap > this -> uncertain

VERDICTS = ("safe-to-evict", "load-bearing", "uncertain")


@dataclass
class EvictionVerdict:
    """One replay-proven verdict for one persisted tool output."""

    tool_call_id: str
    tool_name: str
    footprint: ToolOutputFootprint
    replay_samples: int
    action_overlap: float
    cross_sample_std: float
    verdict: str  # one of VERDICTS, or "pending" / "not-replayed"
    determinism_note: str
    replayed: bool = False

    def as_dict(self) -> dict:
        return {
            "tool_call_id": self.tool_call_id,
            "tool_name": self.tool_name,
            "footprint": self.footprint.as_dict(),
            "replay_samples": self.replay_samples,
            "action_overlap": round(self.action_overlap, 3),
            "cross_sample_std": round(self.cross_sample_std, 3),
            "verdict": self.verdict,
            "determinism_note": self.determinism_note,
            "replayed": self.replayed,
        }


@dataclass
class ReplayConfig:
    n_samples: int = 3
    top_k: int = 5
    safe_threshold: float = SAFE_THRESHOLD
    load_threshold: float = LOAD_THRESHOLD
    variance_threshold: float = VARIANCE_THRESHOLD
    model: str = ""  # override; empty -> infer from session
    max_output_tokens: int = 1024


class ReplayBackend(Protocol):
    """Produces N action-distribution samples for one ablation."""

    def sample_actions(
        self,
        messages: list[dict[str, Any]],
        model: str,
        n: int,
        max_output_tokens: int,
    ) -> list[set[str]]:
        """Return ``n`` sets of tool names the model called under ablation."""

    # Sentinel: backends that did NOT actually call a model.
    is_live: bool


def jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity of two tool-name sets; both-empty = 1.0 (agreement)."""

    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def original_actions(session: Session, after_turn: int) -> set[str]:
    """Tool names the assistant actually called in the first turn after ``after_turn``."""

    nxt = session.next_assistant_turn_after(after_turn)
    if nxt is None:
        return set()
    return {
        str(b.get("name", ""))
        for b in nxt.content_blocks
        if b.get("type") == "tool_use"
    } - {""}


def _ablation_messages(
    session: Session, candidate_id: str, up_to_index: int
) -> list[dict[str, Any]]:
    """Rebuild API messages up to ``up_to_index`` minus the candidate's pair.

    The candidate's ``tool_use`` (assistant side) and ``tool_result`` (user
    side) are dropped together so the ablated transcript still satisfies the
    messages API invariant that every tool_use has a matching tool_result.

    Real transcripts can break that invariant on their own — an interrupted
    session leaves a tool_use with no result anywhere, and a tool_result
    whose originating call line was lost has no use — so both orphan kinds
    are dropped as well. Filtering can also empty a message out (a
    thinking-only assistant event, the candidate-pair removal), which would
    leave two same-role messages adjacent; the messages API requires
    alternating roles, so surviving same-role neighbours are merged and any
    leading assistant messages are dropped.
    """

    # tool_use ids whose result will be present in the rebuilt transcript:
    # any result block within range that is not the candidate's own.
    answered: set[str] = set()
    for event in session.events:
        if event.index > up_to_index:
            break
        for block in event.content_blocks:
            if (
                block.get("type") == "tool_result"
                and str(block.get("tool_use_id", "")) != candidate_id
            ):
                answered.add(str(block.get("tool_use_id", "")))

    rebuilt: list[dict[str, Any]] = []
    for event in session.events:
        if event.index > up_to_index:
            break
        if event.role == "system":
            continue
        kept: list[dict[str, Any]] = []
        for block in event.content_blocks:
            btype = block.get("type")
            if btype == "thinking":
                continue  # API rejects input thinking blocks for many models
            if btype == "tool_use":
                bid = str(block.get("id", ""))
                if bid == candidate_id or bid not in answered:
                    continue  # candidate's call, or an orphaned call with no result
            if btype == "tool_result":
                rid = str(block.get("tool_use_id", ""))
                if rid == candidate_id or rid not in session.tool_uses:
                    continue  # candidate's output, or a result with no call
            kept.append(dict(block))
        if not kept:
            continue  # avoid empty-content API errors
        if rebuilt and rebuilt[-1]["role"] == event.role:
            rebuilt[-1]["content"].extend(dict(b) for b in kept)
        else:
            rebuilt.append({"role": event.role, "content": [dict(b) for b in kept]})
    # The messages API requires the transcript to open with a user turn.
    while rebuilt and rebuilt[0]["role"] != "user":
        rebuilt.pop(0)
    return rebuilt


def _decide(
    per_sample: list[float],
    cfg: ReplayConfig,
    *,
    original_had_actions: bool,
) -> tuple[float, float, str]:
    """Apply the variance-gated verdict rule.

    A definitive verdict needs both a measured sample set and a comparison that
    can discriminate. Fewer than two samples leaves the variance gate inactive,
    and when the original decision issued no tool call an empty sample agrees
    with an empty original trivially; neither is evidence of safety.
    """

    action_overlap = statistics.fmean(per_sample) if per_sample else 0.0
    std = statistics.pstdev(per_sample) if len(per_sample) > 1 else 0.0
    if (
        len(per_sample) < 2
        or std > cfg.variance_threshold
        or (not original_had_actions and all(v == 1.0 for v in per_sample))
    ):
        verdict = "uncertain"
    elif action_overlap >= cfg.safe_threshold:
        verdict = "safe-to-evict"
    elif action_overlap <= cfg.load_threshold:
        verdict = "load-bearing"
    else:
        verdict = "uncertain"
    return action_overlap, std, verdict


def replay_candidate(
    session: Session,
    footprint: ToolOutputFootprint,
    backend: ReplayBackend,
    cfg: ReplayConfig,
) -> EvictionVerdict:
    """Replay one candidate and assign a replay-proven verdict."""

    nxt = session.next_assistant_turn_after(footprint.origin_turn)
    original = original_actions(session, footprint.origin_turn)
    note_base = f"temp=0, N={cfg.n_samples}, action-distribution Jaccard"

    if nxt is None:
        # No downstream decision to diff against: nothing to break, so evicting
        # cannot change a decision that never happened.
        return EvictionVerdict(
            tool_call_id=footprint.tool_call_id,
            tool_name=footprint.tool_name,
            footprint=footprint,
            replay_samples=0,
            action_overlap=1.0,
            cross_sample_std=0.0,
            verdict="safe-to-evict",
            determinism_note="no downstream turn to diverge; eviction cannot change a future decision",
            replayed=False,
        )

    model = cfg.model or _infer_model(session)
    messages = _ablation_messages(session, footprint.tool_call_id, up_to_index=nxt.index - 1)
    if not messages:
        return EvictionVerdict(
            tool_call_id=footprint.tool_call_id,
            tool_name=footprint.tool_name,
            footprint=footprint,
            replay_samples=0,
            action_overlap=0.0,
            cross_sample_std=0.0,
            verdict="uncertain",
            determinism_note="ablated transcript is empty; cannot replay",
            replayed=False,
        )

    samples = backend.sample_actions(
        messages, model, cfg.n_samples, cfg.max_output_tokens
    )
    per_sample = [jaccard(original, s) for s in samples]
    overlap, std, verdict = _decide(
        per_sample, cfg, original_had_actions=bool(original)
    )
    note = f"{note_base}; variance gate>{cfg.variance_threshold} (std>{cfg.variance_threshold} => uncertain)"
    if len(samples) < 2:
        # With fewer than two samples pstdev is always 0.0, so the variance gate
        # is inactive; a definitive verdict on one (or zero) samples would be
        # false confidence, so _decide forces uncertain.
        note += "; <2 samples returned: variance gate inactive, treat as provisional"
    if per_sample and not original and all(v == 1.0 for v in per_sample):
        note += (
            "; original decision issued no tool call, so empty-vs-empty "
            "agreement is vacuous"
        )
    return EvictionVerdict(
        tool_call_id=footprint.tool_call_id,
        tool_name=footprint.tool_name,
        footprint=footprint,
        replay_samples=len(samples),
        action_overlap=overlap,
        cross_sample_std=std,
        verdict=verdict,
        determinism_note=note,
        replayed=getattr(backend, "is_live", False),
    )


def _infer_model(session: Session) -> str:
    for e in session.events:
        if e.role == "assistant" and e.model:
            return e.model
    return "claude-3-5-sonnet-20241022"


def _sdk_supports_temperature() -> bool:
    """True when the installed SDK declares ``messages.create(temperature=...)``."""

    try:
        from anthropic.resources.messages import Messages  # type: ignore

        return "temperature" in inspect.signature(Messages.create).parameters
    except (ImportError, TypeError, ValueError):
        return False


def _tool_definitions(tool_names: Iterable[str] | None) -> list[dict[str, Any]]:
    """Minimal tool declarations so a replay can elicit ``tool_use`` actions.

    A transcript records which tools the agent called, not their input schemas,
    and the verdict compares tool NAMES, so a permissive object schema is enough
    for the model to emit a ``tool_use`` block with that name.
    """

    names = sorted({name for name in (tool_names or ()) if name})
    return [
        {
            "name": name,
            "description": f"Tool {name} observed in the original session.",
            "input_schema": {"type": "object"},
        }
        for name in names
    ]


class AnthropicBackend:
    """Live replay backend that calls the Anthropic messages API."""

    is_live = True

    def __init__(
        self,
        api_key: str | None = None,
        client: Any = None,
        tool_names: Iterable[str] | None = None,
    ) -> None:
        # Lazy import so the package imports without anthropic installed.
        if client is not None:
            self._client = client
        else:
            if api_key is None:
                api_key = os.environ.get("ANTHROPIC_API_KEY", "")
            if not api_key:
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is required for replay; set it or run without --replay"
                )
            import anthropic  # type: ignore

            self._client = anthropic.Anthropic(api_key=api_key)
        if not _sdk_supports_temperature():
            # temp=0 is the stated determinism mechanism. An SDK that does not
            # declare the parameter cannot prove it, so fail closed instead of
            # sending a kwarg it rejects or sampling at the provider default
            # while the report still claims temp=0.
            raise RuntimeError(
                "installed anthropic SDK does not declare "
                "messages.create(temperature=...); temperature=0 replay cannot be "
                "proven — install anthropic>=0.40.0,<1.0"
            )
        self._tools = _tool_definitions(tool_names)

    def sample_actions(
        self,
        messages: list[dict[str, Any]],
        model: str,
        n: int,
        max_output_tokens: int,
    ) -> list[set[str]]:
        out: list[set[str]] = []
        for _ in range(n):
            request: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "max_tokens": max_output_tokens,
                "temperature": 0,
            }
            if self._tools:
                # Without tools in the request the API cannot emit tool_use
                # blocks, so every sample would be an empty action set.
                request["tools"] = self._tools
            resp = self._client.messages.create(**request)
            out.append(_extract_tool_names(resp))
        return out


def _extract_tool_names(resp: Any) -> set[str]:
    names: set[str] = set()
    content = getattr(resp, "content", None)
    if content is None and isinstance(resp, dict):
        content = resp.get("content", [])
    if content is None:
        return names
    for block in content:
        if isinstance(block, dict):
            if block.get("type") == "tool_use" and block.get("name"):
                names.add(str(block["name"]))
        elif getattr(block, "type", None) == "tool_use":
            name = getattr(block, "name", None)
            if name:
                names.add(str(name))
    return names


def pending_verdict(footprint: ToolOutputFootprint, reason: str) -> EvictionVerdict:
    """A non-replayed verdict (replay skipped) — never claims safety."""

    return EvictionVerdict(
        tool_call_id=footprint.tool_call_id,
        tool_name=footprint.tool_name,
        footprint=footprint,
        replay_samples=0,
        action_overlap=0.0,
        cross_sample_std=0.0,
        verdict="pending",
        determinism_note=reason,
        replayed=False,
    )
