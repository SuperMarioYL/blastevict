"""Tests for the replay-proven eviction verdict (the defensible primitive).

The verdict rule is variance-gated: temperature=0 still has residual
non-determinism on frontier models, so high cross-sample variance forces an
UNCERTAIN verdict and never a false SAFE-TO-EVICT. These tests exercise the
rule with a deterministic fake backend so no API key is required.
"""

from blastevict.ingest import Event, Session, ToolUse, ToolResult
from blastevict.replay import (
    ReplayConfig,
    _ablation_messages,
    jaccard,
    replay_candidate,
)
from blastevict.trace import ToolOutputFootprint


class FakeBackend:
    """Returns canned action-sets so the verdict rule is deterministic in tests."""

    is_live = False

    def __init__(self, sample_sets):
        self._sets = sample_sets

    def sample_actions(self, messages, model, n, max_output_tokens):
        return list(self._sets[:n])


def _make_session():
    """Minimal session: user -> Read(toolu_A) -> result -> assistant Grep -> result."""
    session = Session(source="<test>")
    session.events = [
        Event(index=0, role="user", content_blocks=[{"type": "text", "text": "go"}]),
        Event(
            index=1,
            role="assistant",
            content_blocks=[{"type": "tool_use", "id": "toolu_A", "name": "Read", "input": {}}],
            model="claude-sonnet-4-5",
        ),
        Event(
            index=2,
            role="user",
            content_blocks=[
                {"type": "tool_result", "tool_use_id": "toolu_A", "content": "x" * 400}
            ],
        ),
        # The decision we replay: assistant calls Grep after seeing toolu_A.
        Event(
            index=3,
            role="assistant",
            content_blocks=[{"type": "tool_use", "id": "toolu_B", "name": "Grep", "input": {}}],
            model="claude-sonnet-4-5",
        ),
        Event(
            index=4,
            role="user",
            content_blocks=[
                {"type": "tool_result", "tool_use_id": "toolu_B", "content": "y" * 40}
            ],
        ),
        Event(index=5, role="assistant", content_blocks=[{"type": "text", "text": "done"}]),
    ]
    session.tool_uses = {
        "toolu_A": ToolUse("toolu_A", "Read", {}, 1),
        "toolu_B": ToolUse("toolu_B", "Grep", {}, 3),
    }
    session.tool_results = {
        "toolu_A": ToolResult("toolu_A", "x" * 400, 2),
        "toolu_B": ToolResult("toolu_B", "y" * 40, 4),
    }
    return session


def _footprint():
    return ToolOutputFootprint(
        tool_call_id="toolu_A",
        tool_name="Read",
        origin_turn=2,
        propagated_turns=[3, 5],
        token_footprint=200,
        per_turn_tokens=100,
        propagation_depth=2,
    )


def test_jaccard_conventions():
    assert jaccard(set(), set()) == 1.0  # both-empty = agreement
    assert jaccard({"Grep"}, {"Grep"}) == 1.0
    assert jaccard({"Grep"}, {"Edit"}) == 0.0
    assert abs(jaccard({"Grep", "Bash"}, {"Grep", "Edit"}) - 1 / 3) < 1e-9


def test_ablation_removes_candidate_pair():
    session = _make_session()
    # Rebuild messages up to the decision (event 3) minus toolu_A's pair.
    msgs = _ablation_messages(session, "toolu_A", up_to_index=2)
    for m in msgs:
        for b in m["content"]:
            assert not (b.get("type") == "tool_use" and b.get("id") == "toolu_A")
            assert not (
                b.get("type") == "tool_result" and b.get("tool_use_id") == "toolu_A"
            )
    # The assistant tool_use for toolu_A must be gone (no dangling call).
    assert all(
        b.get("type") != "tool_use" or b.get("id") != "toolu_A"
        for m in msgs for b in m["content"]
    )


def test_safe_to_evict_when_samples_match_original():
    session = _make_session()
    fp = _footprint()
    backend = FakeBackend([{"Grep"}, {"Grep"}, {"Grep"}])
    verdict = replay_candidate(session, fp, backend, ReplayConfig())
    assert verdict.verdict == "safe-to-evict"
    assert verdict.action_overlap == 1.0
    assert verdict.cross_sample_std == 0.0
    assert "temp=0" in verdict.determinism_note


def test_load_bearing_when_replay_diverges():
    session = _make_session()
    fp = _footprint()
    backend = FakeBackend([{"Edit"}, {"Edit"}, {"Edit"}])
    verdict = replay_candidate(session, fp, backend, ReplayConfig())
    assert verdict.verdict == "load-bearing"
    assert verdict.action_overlap == 0.0


def test_uncertain_on_high_variance_never_false_safe():
    """The central safety property: disagreement => uncertain, never safe-to-evict."""
    session = _make_session()
    fp = _footprint()
    # Samples disagree with each other (Grep vs Edit vs Bash): variance high.
    backend = FakeBackend([{"Grep"}, {"Edit"}, {"Bash"}])
    verdict = replay_candidate(session, fp, backend, ReplayConfig())
    assert verdict.verdict == "uncertain"

    # Even when the mean overlap is high, disagreement => uncertain.
    backend = FakeBackend([{"Grep", "extra"}, {"Grep"}, {"Grep"}])
    verdict = replay_candidate(session, fp, backend, ReplayConfig())
    assert verdict.verdict == "uncertain"


def test_no_downstream_turn_is_safe_to_evict():
    """If nothing follows the output, eviction cannot change a future decision."""
    session = Session(source="<test>")
    session.events = [
        Event(index=0, role="user", content_blocks=[{"type": "text", "text": "go"}]),
        Event(
            index=1, role="assistant", content_blocks=[{"type": "tool_use", "id": "z", "name": "Bash", "input": {}}], model="m"
        ),
        Event(
            index=2, role="user", content_blocks=[{"type": "tool_result", "tool_use_id": "z", "content": "x" * 200}]
        ),
    ]
    session.tool_uses = {"z": ToolUse("z", "Bash", {}, 1)}
    session.tool_results = {"z": ToolResult("z", "x" * 200, 2)}
    fp = ToolOutputFootprint("z", "Bash", 2, [], 0, 50, 0)
    verdict = replay_candidate(session, fp, FakeBackend([]), ReplayConfig())
    assert verdict.verdict == "safe-to-evict"
    assert verdict.replay_samples == 0
    assert "no downstream" in verdict.determinism_note
