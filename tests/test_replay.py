"""Tests for the replay-proven eviction verdict (the defensible primitive).

The verdict rule is variance-gated: temperature=0 still has residual
non-determinism on frontier models, so high cross-sample variance forces an
UNCERTAIN verdict and never a false SAFE-TO-EVICT. These tests exercise the
rule with a deterministic fake backend so no API key is required.
"""

import inspect

import pytest

from blastevict.ingest import Event, Session, ToolResult, ToolUse
from blastevict.replay import (
    AnthropicBackend,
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


# ------------------------------------------- transcript invariant sanitizing


def _orphan_session():
    """Assistant issued toolu_A that never got a result (interrupted), and a
    tool_result for toolu_B whose call line was lost."""
    session = Session(source="<orphan>")
    session.events = [
        Event(index=0, role="user", content_blocks=[{"type": "text", "text": "go"}]),
        Event(index=1, role="assistant", content_blocks=[
            {"type": "tool_use", "id": "tA", "name": "Read", "input": {}}], model="m"),
        Event(index=2, role="user", content_blocks=[
            {"type": "tool_result", "tool_use_id": "tB", "content": "orphan result"}]),
        Event(index=3, role="assistant", content_blocks=[
            {"type": "tool_use", "id": "tC", "name": "Grep", "input": {}}], model="m"),
        Event(index=4, role="user", content_blocks=[
            {"type": "tool_result", "tool_use_id": "tC", "content": "y"}]),
    ]
    session.tool_uses = {"tA": ToolUse("tA", "Read", {}, 1), "tC": ToolUse("tC", "Grep", {}, 3)}
    session.tool_results = {"tB": ToolResult("tB", "orphan result", 2), "tC": ToolResult("tC", "y", 4)}
    return session


def test_ablation_drops_orphan_tool_use_and_result():
    """Rebuilt messages must satisfy: every tool_use has a matching tool_result.

    v0.1.0 regression: only the ablated candidate's pair was removed, so an
    interrupted call (tool_use with no result) or a result with no call reached
    the live API and every replay died on a 400.
    """
    session = _orphan_session()
    msgs = _ablation_messages(session, "tB", up_to_index=4)
    uses = [b["id"] for m in msgs for b in m["content"] if b.get("type") == "tool_use"]
    results = [
        b["tool_use_id"] for m in msgs for b in m["content"] if b.get("type") == "tool_result"
    ]
    # tA (no result anywhere) dropped; tC has its result; tB's orphan result dropped.
    assert uses == ["tC"]
    assert results == ["tC"]


def test_ablation_merges_consecutive_same_role_messages():
    """A thinking-only assistant event must not leave two user messages adjacent.

    v0.1.0 regression: the emptied assistant message was dropped but its
    neighbours were not merged, and the messages API requires alternating roles.
    """
    session = Session(source="<alt>")
    session.events = [
        Event(index=0, role="user", content_blocks=[{"type": "text", "text": "go"}]),
        Event(index=1, role="assistant", content_blocks=[
            {"type": "thinking", "thinking": "hmm"}], model="m"),
        Event(index=2, role="user", content_blocks=[{"type": "text", "text": "again"}]),
        Event(index=3, role="assistant", content_blocks=[
            {"type": "text", "text": "working"}], model="m"),
        Event(index=4, role="user", content_blocks=[{"type": "text", "text": "ok"}]),
    ]
    session.tool_uses = {}
    session.tool_results = {}
    msgs = _ablation_messages(session, "none", up_to_index=4)
    roles = [m["role"] for m in msgs]
    assert roles == ["user", "assistant", "user"]
    # Merged user content kept both text blocks.
    assert [b["text"] for b in msgs[0]["content"]] == ["go", "again"]


def test_ablation_transcript_opens_with_user_role():
    session = Session(source="<lead>")
    session.events = [
        Event(index=0, role="assistant", content_blocks=[{"type": "text", "text": "hi"}], model="m"),
        Event(index=1, role="user", content_blocks=[{"type": "text", "text": "go"}]),
        Event(index=2, role="assistant", content_blocks=[
            {"type": "tool_use", "id": "tL", "name": "Grep", "input": {}}], model="m"),
    ]
    session.tool_uses = {}
    session.tool_results = {}
    msgs = _ablation_messages(session, "tL", up_to_index=2)
    assert msgs and msgs[0]["role"] == "user"


# ------------------------------------------------- verdict-rule confidence


def test_single_sample_replay_is_flagged_provisional():
    """With <2 samples the variance gate is dead — the note must say so."""
    session = _make_session()
    fp = _footprint()
    backend = FakeBackend([{"Grep"}])  # would show max variance with 3 samples
    verdict = replay_candidate(session, fp, backend, ReplayConfig(n_samples=1))
    assert verdict.cross_sample_std == 0.0
    assert "variance gate inactive" in verdict.determinism_note


# --------------------------------------------- per-candidate failure isolation


class FlakyBackend:
    """Raises for the first replayed candidate, agrees for the rest."""

    is_live = True

    def __init__(self):
        self.calls = 0

    def sample_actions(self, messages, model, n, max_output_tokens):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("429 rate limited")
        return [{"Grep"}] * n


def test_replay_top_candidates_isolates_backend_failure():
    """One failing candidate yields uncertain-with-reason; the rest still replay."""
    from blastevict.cli import replay_top_candidates

    session = _make_session()
    fp_a = ToolOutputFootprint("toolu_A", "Read", 2, [3, 5], 200, 100, 2)
    fp_b = ToolOutputFootprint("toolu_B", "Grep", 4, [5], 20, 20, 1)
    verdicts = replay_top_candidates(
        session, [fp_a, fp_b], top_k=2, backend=FlakyBackend(),
        cfg=ReplayConfig(), n_samples=3,
    )
    assert verdicts["toolu_A"].verdict == "uncertain"
    assert "replay failed" in verdicts["toolu_A"].determinism_note
    assert "safety not proven" in verdicts["toolu_A"].determinism_note
    # toolu_B was still replayed (3 samples) — the failure did not abort the run.
    assert verdicts["toolu_B"].replay_samples == 3
    assert verdicts["toolu_B"].verdict == "load-bearing"  # original turn was text-only


# ----------------------------------------------- live SDK call compatibility


def test_backend_request_matches_installed_sdk_signature():
    """sample_actions must only send kwargs the installed SDK accepts.

    v0.2.0 regression: the backend always passed temperature=0, but anthropic
    1.x removed that parameter from Messages.create. Against a >=1.0 SDK every
    replay sample raised TypeError, and because per-candidate failures are
    isolated, the flagship verdict silently degraded to "uncertain" instead of
    failing loudly. The dependency ceiling in pyproject.toml keeps the
    installed SDK compatible; this test fails if that ever slips.
    """
    pytest.importorskip("anthropic")
    from anthropic.resources.messages import Messages

    accepted = set(inspect.signature(Messages.create).parameters)
    sent: list[dict] = []

    class FakeResponse:
        content = []

    class FakeMessages:
        def create(self, **kwargs):
            sent.append(kwargs)
            return FakeResponse()

    class FakeClient:
        messages = FakeMessages()

    backend = AnthropicBackend(client=FakeClient())
    out = backend.sample_actions([{"role": "user", "content": "go"}], "m", 2, 16)

    assert out == [set(), set()]  # no tool_use blocks in the response
    assert len(sent) == 2
    unknown = set(sent[0]) - accepted
    assert not unknown, f"installed SDK rejects these kwargs: {sorted(unknown)}"
    assert sent[0]["temperature"] == 0
