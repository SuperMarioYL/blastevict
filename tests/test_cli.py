"""CLI contract tests: --version, --n-samples guard, --model wiring."""

import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

import blastevict.cli as cli_module
from blastevict import __version__
from blastevict.cli import app

runner = CliRunner()


def test_version_flag_prints_package_version():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_n_samples_below_two_is_rejected():
    """One sample makes the variance gate structurally dead — false confidence.

    The session path is valid, so a non-zero exit can only come from the
    --n-samples guard. The rendered message is deliberately not asserted on:
    typer/rich error panels vary with terminal detection (ANSI folding made a
    substring assertion red on CI but green locally).
    """
    result = runner.invoke(
        app, ["analyze", "examples/sample_session.jsonl", "--n-samples", "1"]
    )
    assert result.exit_code != 0
    ok_result = runner.invoke(
        app, ["analyze", "examples/sample_session.jsonl", "--n-samples", "2", "--no-replay"]
    )
    assert ok_result.exit_code == 0


def test_model_override_reaches_replay_backend(monkeypatch):
    recorded = {}

    class RecordingBackend:
        is_live = True

        def __init__(self, **kwargs):
            recorded["constructed"] = True
            recorded["tool_names"] = kwargs.get("tool_names")

        def sample_actions(self, messages, model, n, max_output_tokens):
            recorded["model"] = model
            return [{"Grep"}] * n

    monkeypatch.setattr(cli_module, "AnthropicBackend", RecordingBackend)
    result = runner.invoke(
        app,
        ["analyze", "examples/sample_session.jsonl", "--model", "claude-sonnet-test", "--json"],
        env={"ANTHROPIC_API_KEY": "test-key"},
    )
    assert result.exit_code == 0, result.output
    assert recorded.get("model") == "claude-sonnet-test"


def test_cli_passes_session_tool_names_to_backend(monkeypatch):
    """The live request must declare the tools the session actually used."""
    recorded = {}

    class RecordingBackend:
        is_live = True

        def __init__(self, **kwargs):
            recorded.update(kwargs)

        def sample_actions(self, messages, model, n, max_output_tokens):
            return [{"Grep"}] * n

    monkeypatch.setattr(cli_module, "AnthropicBackend", RecordingBackend)
    result = runner.invoke(
        app,
        ["analyze", "examples/sample_session.jsonl", "--json"],
        env={"ANTHROPIC_API_KEY": "test-key"},
    )
    assert result.exit_code == 0, result.output
    assert set(recorded["tool_names"]) == {"Read", "Grep", "Bash", "Edit"}


def test_analyze_json_smoke_replay_off():
    result = runner.invoke(
        app, ["analyze", "examples/sample_session.jsonl", "--no-replay", "--json"]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["version"] == __version__
    assert payload["replay_ran"] is False
    assert all(row["verdict"]["verdict"] == "pending" for row in payload["rows"])


# ------------------------------------------------- unreadable session contract


def test_undecodable_session_reports_cleanly(tmp_path):
    """A binary/gzipped export must not print a traceback.

    v0.2.0 regression: parse_session() was called unguarded, so invalid UTF-8
    escaped as a UnicodeDecodeError traceback with exit code 1 instead of the
    clean exit 2 the not-a-file branch already promised.
    """
    bad = tmp_path / "session.jsonl"
    bad.write_bytes(b"\xff\xfe\x00garbage")
    result = runner.invoke(app, ["analyze", str(bad), "--no-replay"])
    assert result.exit_code == 2, result.output
    assert "Cannot read session" in result.output
    assert "Traceback" not in result.output


def test_permission_denied_session_reports_cleanly(tmp_path):
    """Same contract for an unreadable file (PermissionError)."""
    if os.geteuid() == 0:
        pytest.skip("root ignores file permission bits")
    path = tmp_path / "session.jsonl"
    path.write_text('{"type":"user","message":{"role":"user","content":"hi"}}\n')
    path.chmod(0)
    try:
        result = runner.invoke(app, ["analyze", str(path), "--no-replay"])
    finally:
        path.chmod(0o600)
    assert result.exit_code == 2, result.output
    assert "Cannot read session" in result.output
    assert "Traceback" not in result.output


def test_unparseable_session_is_rejected(tmp_path):
    """A file with no message-bearing line is not a session, not a clean zero-row pass.

    v0.3.0 regression: ingest tolerates corrupt lines, so a fully unparseable
    file produced an empty Session and the CLI printed "No persisted tool
    outputs found" with exit 0 — a false pass on a file it never parsed.
    """
    path = tmp_path / "garbage.jsonl"
    path.write_text('this is not json\n{"x": 1}\nalso not json\n')
    result = runner.invoke(app, ["analyze", str(path), "--no-replay"])
    assert result.exit_code == 2, result.output
    assert "No parseable session events" in result.output
    assert "Traceback" not in result.output


def test_session_without_tool_outputs_still_exits_zero(tmp_path):
    """A real chat-only session is a valid analysis with nothing to evict."""
    path = tmp_path / "chat.jsonl"
    path.write_text(
        json.dumps({"type": "user", "message": {"role": "user", "content": "hi"}}) + "\n"
    )
    result = runner.invoke(app, ["analyze", str(path), "--no-replay"])
    assert result.exit_code == 0, result.output
    assert "No persisted tool outputs" in result.output


# ------------------------------------------------------- replay skip reason


def test_no_replay_reason_is_not_blamed_on_missing_key():
    """The report must name --no-replay, not a missing key, when the flag caused it.

    v0.2.0 regression: report._determinism_note hardcoded "ANTHROPIC_API_KEY
    not set" for every non-replayed report, contradicting the per-row pending
    note in the same payload — and it did so even with the key exported.
    """
    result = runner.invoke(
        app,
        ["analyze", "examples/sample_session.jsonl", "--no-replay", "--json"],
        env={"ANTHROPIC_API_KEY": "test-key"},
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert "--no-replay" in payload["determinism_note"]
    assert "ANTHROPIC_API_KEY" not in payload["determinism_note"]
    assert (
        payload["rows"][0]["verdict"]["determinism_note"]
        == "replay skipped (--no-replay)"
    )


def test_backend_init_failure_reports_its_own_reason(monkeypatch):
    """An unusable backend must not be reported as a missing key either."""

    class BrokenBackend:
        def __init__(self, **kwargs):
            raise RuntimeError("anthropic not installed")

    monkeypatch.setattr(cli_module, "AnthropicBackend", BrokenBackend)
    result = runner.invoke(
        app,
        ["analyze", "examples/sample_session.jsonl", "--json"],
        env={"ANTHROPIC_API_KEY": "test-key"},
    )
    assert result.exit_code == 0, result.output
    # The diagnostic goes to stderr; stdout must stay valid JSON.
    assert "Replay unavailable" in result.stderr
    payload = json.loads(result.stdout)
    assert "replay backend unavailable" in payload["determinism_note"]
    assert "anthropic not installed" in payload["determinism_note"]
    assert "replay backend unavailable" in payload["rows"][0]["verdict"]["determinism_note"]


# ------------------------------------------------------ documented artifact


def test_demo_results_artifact_matches_cli_json():
    """docs/demo-results.json must carry the real --json payload.

    The README (both locales) tells readers the machine-readable output mirrors
    this file; v0.2.0's copy had a different row shape, which is a documented
    shape the code never emitted.
    """
    result = runner.invoke(
        app,
        ["analyze", "examples/sample_session.jsonl", "--json"],
        env={"ANTHROPIC_API_KEY": ""},
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    artifact = json.loads(Path("docs/demo-results.json").read_text())
    assert artifact["report"] == payload
    assert artifact["version"] == payload["version"]
