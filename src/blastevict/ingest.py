"""Ingest a Claude Code session JSONL into a turn model.

The session file is a sequence of JSON objects, one per line. Each carries a
``message`` with a ``role`` ("user" / "assistant") and a ``content`` field that
is either a string or a list of typed blocks:

- ``{"type": "text", "text": ...}``
- ``{"type": "tool_use", "id": "toolu_...", "name": "Read", "input": {...}}``
- ``{"type": "tool_result", "tool_use_id": "toolu_...", "content": ...}``
- ``{"type": "thinking", ...}``

ingest.py is intentionally tolerant: lines that are not valid JSON, or that do
not carry a message, are skipped rather than aborting the whole session. The
output is an ordered list of events plus a registry of tool outputs keyed by
``tool_use_id``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator


def estimate_tokens(text: str) -> int:
    """Cheap, deterministic token estimate (~4 chars per token).

    This is deliberately a heuristic so the trace is reproducible without a
    tokenizer dependency. It under-counts code-heavy output and over-counts
    prose; the ranking it produces is stable, which is what the footprint needs.
    """

    if not text:
        return 0
    return max(1, len(text) // 4)


@dataclass
class ToolUse:
    """A tool call issued by the assistant."""

    tool_call_id: str
    name: str
    input: dict[str, Any]
    turn: int  # event index where the call was issued


@dataclass
class ToolResult:
    """A persisted tool output paired to its originating call."""

    tool_call_id: str
    content: str  # flattened text content of the result
    turn: int  # event index where the result was received


@dataclass
class Event:
    """One message-bearing line of the session, in order."""

    index: int
    role: str  # "user" | "assistant" | "system"
    content_blocks: list[dict[str, Any]]
    timestamp: str = ""
    uuid: str = ""
    model: str = ""
    is_compaction: bool = False


@dataclass
class Session:
    """Parsed session: ordered events + tool-call/output registry."""

    source: str
    events: list[Event] = field(default_factory=list)
    tool_uses: dict[str, ToolUse] = field(default_factory=dict)
    tool_results: dict[str, ToolResult] = field(default_factory=dict)

    @property
    def assistant_turns(self) -> list[Event]:
        return [e for e in self.events if e.role == "assistant"]

    def next_assistant_turn_after(self, index: int) -> Event | None:
        for e in self.events:
            if e.index > index and e.role == "assistant":
                return e
        return None


def _flatten_content(content: Any) -> list[dict[str, Any]]:
    """Normalize a message's ``content`` into a list of block dicts."""

    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return [b for b in content if isinstance(b, dict)]
    return []


def _block_text(block: dict[str, Any]) -> str:
    """Best-effort text extraction from a single content block."""

    if not isinstance(block, dict):
        return ""
    btype = block.get("type")
    if btype == "text":
        return str(block.get("text", ""))
    if btype == "tool_use":
        return json.dumps(block.get("input", {}), ensure_ascii=False, sort_keys=True)
    if btype == "tool_result":
        return _result_text(block.get("content"))
    if btype == "thinking":
        return str(block.get("thinking", ""))
    return json.dumps(block, ensure_ascii=False, sort_keys=True)


def _result_text(content: Any) -> str:
    """Flatten a tool_result ``content`` field (string or block list)."""

    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for b in content:
            if isinstance(b, dict):
                parts.append(str(b.get("text", _block_text(b))))
            else:
                parts.append(str(b))
        return "\n".join(parts)
    return json.dumps(content, ensure_ascii=False, sort_keys=True)


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def parse_session(path: str | Path) -> Session:
    """Parse a Claude Code session JSONL into a :class:`Session`."""

    path = Path(path)
    session = Session(source=str(path))
    for index, obj in enumerate(_iter_jsonl(path)):
        message = obj.get("message")
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or obj.get("type") or "").lower()
        if role not in {"user", "assistant", "system"}:
            continue
        blocks = _flatten_content(message.get("content"))
        event = Event(
            index=index,
            role=role,
            content_blocks=blocks,
            timestamp=str(obj.get("timestamp", "")),
            uuid=str(obj.get("uuid", "")),
            model=str(message.get("model", "")),
            is_compaction=str(obj.get("type", "")).lower() == "summary"
            or "summary" in str(obj.get("subtype", "")).lower(),
        )
        session.events.append(event)

        for block in blocks:
            btype = block.get("type")
            if btype == "tool_use":
                call_id = str(block.get("id", ""))
                if call_id:
                    session.tool_uses[call_id] = ToolUse(
                        tool_call_id=call_id,
                        name=str(block.get("name", "unknown")),
                        input=block.get("input") or {},
                        turn=index,
                    )
            elif btype == "tool_result":
                call_id = str(block.get("tool_use_id", ""))
                if call_id:
                    session.tool_results[call_id] = ToolResult(
                        tool_call_id=call_id,
                        content=_result_text(block.get("content")),
                        turn=index,
                    )
    return session


def tool_outputs(session: Session) -> list[ToolResult]:
    """Return persisted tool outputs in session order."""

    seen: set[str] = set()
    out: list[ToolResult] = []
    for call_id, result in session.tool_results.items():
        if call_id in seen:
            continue
        seen.add(call_id)
        out.append(result)
    out.sort(key=lambda r: r.turn)
    return out
