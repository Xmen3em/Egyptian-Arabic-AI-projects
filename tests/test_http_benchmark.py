"""The HTTP benchmark harness and the server CLI flag it drives."""

import pytest

from egy_ticket_serving import config as config_module
from egy_ticket_serving.config import get_settings
from egy_ticket_serving.server import app as app_module
from egy_ticket_serving.server.api_key import API_KEY_VARIABLE
from evaluation.run_http_benchmark import server_command, summarize


class _Loaded(Exception):
    pass


def settings_seen_by_server(monkeypatch, argv):
    # main() calls replace_settings permanently; restore the module global after the test.
    monkeypatch.setattr(config_module, "_settings", config_module._settings)
    seen = {}

    def fake_loader(*_args, **_kwargs):
        seen["serving"] = get_settings().serving
        raise _Loaded

    monkeypatch.setenv(API_KEY_VARIABLE, "0" * 32)
    monkeypatch.setattr(app_module, "load_runtime_worker", fake_loader)
    with pytest.raises(_Loaded):
        app_module.main(argv)
    return seen["serving"]


def test_max_batch_tokens_flag_overrides_the_budget(monkeypatch):
    assert settings_seen_by_server(monkeypatch, ["--max-batch-tokens", "1536"]).max_batch_tokens == 1536


def test_without_the_flag_the_server_uses_config(monkeypatch):
    serving = settings_seen_by_server(monkeypatch, [])
    assert serving.max_batch_tokens == config_module.ServingSettings().max_batch_tokens


def test_harness_passes_the_budget_only_when_given():
    assert "--max-batch-tokens" not in server_command(1, 8, 10.0)
    command = server_command(1, 8, 10.0, 1536)
    assert command[command.index("--max-batch-tokens") + 1] == "1536"


def row(latency, ttft, queue, prompt_tokens, retries, event="completed"):
    return {"terminal_event": event, "client_latency_seconds": latency, "client_ttft_seconds": ttft,
            "queue_seconds": queue, "prompt_tokens": prompt_tokens, "admission_429_retries": retries,
            "valid_json": event == "completed", "generated_tokens": 5, "_ended": 10.0, "level_started": 0.0}


def test_summary_reports_queue_ttft_p95_retry_rate_and_prompt_range():
    rows = [row(1.0, 0.5, 0.1, 172, 0), row(2.0, 0.7, 0.3, 218, 3), row(3.0, 0.9, 0.2, 190, 1),
            row(9.0, None, None, None, 2, event="error")]
    summary = summarize(rows)
    assert summary["admission_429_retries"] == 6
    assert summary["admission_429_retries_per_completed"] == 2.0
    assert summary["queue_seconds"] == {"p50": 0.2, "p95": 0.3}
    assert summary["ttft_seconds"] == {"p50": 0.7, "p95": 0.9}
    assert summary["prompt_tokens"] == {"min": 172, "max": 218}
