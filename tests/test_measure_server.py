"""Latency and memory measurement of a running server process."""

import subprocess
import sys

from evaluation.measure_server import process_tree_memory, server_command, summarize


def test_memory_counts_the_python_that_a_virtual_environment_launcher_starts():
    code = "import subprocess, sys; block = b'x' * 60_000_000; subprocess.run([sys.executable, '-c', sys.argv[1]])"
    child = "import sys; block = b'x' * 60_000_000; print('ready', flush=True); sys.stdin.read()"
    process = subprocess.Popen([sys.executable, "-c", code, child], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline().strip() == "ready"
        memory = process_tree_memory(process.pid)
        assert memory["processes"] >= 2
        assert memory["rss_mb"] > 110
    finally:
        process.communicate("")


def test_summary_keeps_failed_requests_in_the_count():
    rows = [{"ok": True, "seconds": value / 10} for value in range(1, 11)] + [{"ok": False, "seconds": 9.0}]
    summary = summarize(rows, wall_seconds=2.0)
    assert (summary["requests"], summary["completed"], summary["errors"]) == (11, 10, 1)
    assert summary["requests_per_second"] == 5.0
    assert summary["latency_ms"] == {"p50": 500.0, "p95": 1000.0, "max": 1000.0}


def test_server_arguments_are_passed_through():
    assert server_command(8123, ["--label-model", "prompt-v1"])[-4:] == ["--port", "8123", "--label-model", "prompt-v1"]
