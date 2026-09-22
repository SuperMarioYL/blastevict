"""Tests for the blast-radius footprint trace (m1 core).

These cover the m1 milestone: ingesting a Claude Code session JSONL and
building the cross-turn blast-radius footprint — the deterministic diagnostic
that the replay verdicts are built on.
"""

import json

from blastevict.ingest import estimate_tokens, parse_session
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


# --------------------------------------------------------------- compaction

_COMPACT_SESSION = [
    {"type": "user", "message": {"role": "user", "content": "go"}, "uuid": "u1"},
    {"type": "assistant", "message": {"role": "assistant", "model": "m",
     "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {}}]}, "uuid": "a1"},
    {"type": "user", "message": {"role": "user",
     "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "x" * 400}]}, "uuid": "u2"},
    # Real Claude Code compaction markers: a standalone summary line (no
    # "message" dict) and an isCompactSummary user event (top-level flag).
    # Both must truncate propagation of outputs produced before them.
    {"type": "summary", "summary": "compacted context", "leafUuid": "a1"},
    {"type": "user", "isCompactSummary": True,
     "message": {"role": "user", "content": "recap?"}, "uuid": "u3"},
    {"type": "assistant", "message": {"role": "assistant", "model": "m",
     "content": [{"type": "tool_use", "id": "t2", "name": "Grep", "input": {}}]}, "uuid": "a2"},
    {"type": "user", "message": {"role": "user",
     "content": [{"type": "tool_result", "tool_use_id": "t2", "content": "y"}]}, "uuid": "u4"},
    {"type": "assistant", "message": {"role": "assistant", "model": "m",
     "content": [{"type": "text", "text": "done"}]}, "uuid": "a3"},
]


def _write_session(tmp_path, lines, bom=False):
    path = tmp_path / "session.jsonl"
    text = "\n".join(json.dumps(line) for line in lines) + "\n"
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8"))
    return path


def test_compaction_markers_truncate_propagation(tmp_path):
    """Outputs produced before a compaction boundary must not propagate past it.

    v0.1.0 regression: standalone summary lines (no message dict) were skipped
    by the ingester and isCompactSummary was never read, so compaction never
    fired on real transcripts and pre-compaction footprints were inflated.
    """
    session = parse_session(_write_session(tmp_path, _COMPACT_SESSION))
    # Both marker styles were recorded as compaction boundaries.
    assert 3 in session.compaction_turns  # standalone summary line
    assert any(e.is_compaction and e.index == 4 for e in session.events)

    footprints = {f.tool_call_id: f for f in build_footprints(session)}
    # t1's result landed at event 2, before the boundary at 3: nothing after.
    assert footprints["t1"].propagation_depth == 0
    assert footprints["t1"].propagated_turns == []
    # t2's result landed after the boundary: normal propagation.
    assert footprints["t2"].propagation_depth == 1


def test_utf8_bom_does_not_drop_first_line(tmp_path):
    """A BOM-prefixed JSONL must parse its first line (utf-8-sig)."""
    path = _write_session(tmp_path, _COMPACT_SESSION[:1], bom=True)
    session = parse_session(path)
    assert len(session.events) == 1
    assert session.events[0].role == "user"


# ----------------------------------------------------------- token estimate


def test_estimate_tokens_cjk_aware():
    # 130 CJK characters cost roughly one token each, not len//4.
    cjk = "读取配置文件并解析其中的字段" * 10
    assert estimate_tokens(cjk) >= 100
    # ASCII behaviour unchanged: ~4 chars per token.
    assert estimate_tokens("a" * 100) == 25
    assert estimate_tokens("") == 0


def test_estimate_tokens_is_deterministic():
    text = "配置 config 混合 mixed 文本"
    assert estimate_tokens(text) == estimate_tokens(text)
