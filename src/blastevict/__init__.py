"""blastevict — blast-radius-proven eviction for coding-agent context.

A CLI that ingests a Claude Code session JSONL, traces how far each persisted
tool output propagated across turns, and replay-proves which ones are safe to
evict without breaking the next decision.
"""

__version__ = "0.4.0"

__all__ = ["__version__"]
