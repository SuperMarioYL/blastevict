"""Tests for the blast-radius footprint trace (m1 core).

These cover the m1 milestone: ingesting a Claude Code session JSONL and
building the cross-turn blast-radius footprint — the deterministic diagnostic
that the replay verdicts are built on.
"""

from blastevict.ingest import parse_session, estimate_tokens
from blastevict.trace import build_footprints, rank_by_footprint

SAMPLE = "examples/sample_session.jsonl"


def _sample_session():
    return parse_session(SAMPLE)


def test_parse_session_counts_events_and_tool_outputs():
    session = _sample_session()
    # 12 message-bearing lines, all valid.
    assert len(session.events) == 12
    assert len(session.tool_results) == 6
    assert set(session.tool_uses) == {
        "toolu_1", "toolu_2", "toolu_3", "toolu_4", "toolu_5", "toolu_6"
    }


def test_footprint_invariant_equals_per_turn_times_depth():
    session = _sample_session()
    footprints = {f.tool_call_id: f for f in build_footprints(session)}
    for call_id, fp in footprints.items():
        assert fp.token_footprint == fp.per_turn_tokens * fp.propagation_depth
        assert fp.per_turn_tokens == estimate_tokens(
            session.tool_results[call_id].content
        )


def test_propagation_depth_matches_assistant_tail():
    """An output produced at turn T persists in every later assistant turn."""
    session = _sample_session()
    footprints = {f.tool_call_id: f for f in build_footprints(session)}

    # toolu_1 produced at event 2; assistant turns after it: 3,5,7,9,11 -> depth 5
    assert footprints["toolu_1"].origin_turn == 2
    assert footprints["toolu_1"].propagation_depth == 5
    assert footprints["toolu_1"].propagated_turns == [3, 5, 7, 9, 11]

    # toolu_6 produced at event 10; only one later assistant turn (11) -> depth 1
    assert footprints["toolu_6"].origin_turn == 10
    assert footprints["toolu_6"].propagation_depth == 1
    assert footprints["toolu_6"].propagated_turns == [11]


def test_rank_by_footprint_orders_largest_first():
    session = _sample_session()
    ranked = rank_by_footprint(build_footprints(session))
    footprints = [f.token_footprint for f in ranked]
    assert footprints == sorted(footprints, reverse=True)
    # The verbose pytest dump (toolu_4) is large and propagates 3 turns -> top.
    assert ranked[0].tool_call_id == "toolu_4"
