"""CLI contract tests: --version, --n-samples guard, --model wiring."""

import json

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

        def __init__(self):
            recorded["constructed"] = True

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


def test_analyze_json_smoke_replay_off():
    result = runner.invoke(
        app, ["analyze", "examples/sample_session.jsonl", "--no-replay", "--json"]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["version"] == __version__
    assert payload["replay_ran"] is False
    assert all(row["verdict"]["verdict"] == "pending" for row in payload["rows"])
