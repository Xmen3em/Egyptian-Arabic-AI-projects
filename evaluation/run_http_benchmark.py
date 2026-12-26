"""Benchmark the real server path: a uvicorn subprocess measured over HTTP/SSE.

Mode label: ``http_uvicorn_single_process``. Requests use the production output cap
from config.py (no runtime cap override) and reviewed validation ticket texts. Each
batching setting runs in a fresh server process; concurrency levels run in order
after one unreported warmup round. This measures one machine; it is not a general
speedup claim.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import threading
import time

import httpx

from egy_ticket_serving.config import get_settings
from egy_ticket_serving.contracts.dataset import Split
from egy_ticket_serving.datasets.manifest import eligible_records, load_records
from egy_ticket_serving.server.api_key import API_KEY_HEADER, API_KEY_VARIABLE
from evaluation.environment import collect_environment
from evaluation.run_benchmark import percentile


MODE = "http_uvicorn_single_process"
# A new key for the servers this process starts. They listen on this computer only and stop with the run.
_KEY = secrets.token_hex(32)
SERVER_ENVIRONMENT = os.environ | {API_KEY_VARIABLE: _KEY}
KEY_HEADERS = {API_KEY_HEADER: _KEY}


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def workload(data_path: Path) -> list[dict]:
    """Every reviewed validation ticket for both tasks, in a fixed order."""
    records = eligible_records(load_records(data_path), Split.VALIDATION)
    return [{"text": record.text, "task": task} for record in records for task in ("routing", "urgency")]


def server_command(port: int, max_batch_size: int, batch_wait_ms: float, max_batch_tokens: int | None = None) -> list[str]:
    command = [
        # This benchmark measures the generation engine, which the server no longer uses by default.
        sys.executable, "-m", "egy_ticket_serving.server.app", "--port", str(port), "--label-model", "prompt-v1",
        "--max-batch-size", str(max_batch_size), "--batch-wait-ms", str(batch_wait_ms),
    ]
    if max_batch_tokens is not None:  # None: the server uses config.py's max_batch_tokens
        command += ["--max-batch-tokens", str(max_batch_tokens)]
    return command


def start_server(port: int, max_batch_size: int, batch_wait_ms: float, log_path: Path,
                 max_batch_tokens: int | None = None) -> subprocess.Popen:
    command = server_command(port, max_batch_size, batch_wait_ms, max_batch_tokens)
    log = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=SERVER_ENVIRONMENT)
    deadline = time.perf_counter() + 300
    while time.perf_counter() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited early; see {log_path}")
        try:
            if httpx.get(f"http://127.0.0.1:{port}/readyz", timeout=2).status_code == 200:
                return process
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    process.kill()
    raise RuntimeError("server did not become ready")


def stream_request(base_url: str, payload: dict) -> dict:
    started = time.perf_counter()
    terminal = None
    first_token = None
    prompt_tokens = None
    rejections = 0
    with httpx.Client(timeout=600, headers=KEY_HEADERS) as client:
        while True:
            with client.stream("POST", f"{base_url}/v1/triage:stream", json=payload) as response:
                status = response.status_code
                if status == 429:  # admission budget/queue full: retry, count it, keep the clock running
                    response.read()
                    rejections += 1
                    time.sleep(0.05)
                    continue
                event = None
                for line in response.iter_lines():
                    if line.startswith("event: "):
                        event = line[7:]
                    elif line.startswith("data: "):
                        if event == "token" and first_token is None:
                            first_token = time.perf_counter()
                        if event == "prefill_started":
                            prompt_tokens = json.loads(line[6:]).get("prompt_tokens")
                        if event in {"completed", "error", "cancelled"}:
                            terminal = {"event": event, **json.loads(line[6:])}
                break
    ended = time.perf_counter()
    terminal = terminal or {}
    return {
        "http_status": status, "terminal_event": terminal.get("event"),
        "client_latency_seconds": ended - started,
        "client_ttft_seconds": (first_token - started) if first_token else None,
        "server_total_seconds": terminal.get("total_seconds"), "queue_seconds": terminal.get("queue_seconds"),
        "generated_tokens": terminal.get("generated_tokens"), "valid_json": terminal.get("valid_json"),
        "stop_reason": terminal.get("stop_reason"), "raw_text": terminal.get("raw_text"),
        "error_code": terminal.get("error_code"), "admission_429_retries": rejections,
        "prompt_tokens": prompt_tokens,
        "_ended": ended,
    }


class ReadinessPoller:
    """Polls /readyz while a level runs; keeps the largest active_requests seen."""

    def __init__(self, base_url: str, interval_seconds: float = 0.5):
        self.base_url = base_url
        self.interval_seconds = interval_seconds
        self.max_active_requests = 0
        self.polls = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        with httpx.Client(timeout=5) as client:
            while not self._stop.is_set():
                try:
                    active = client.get(f"{self.base_url}/readyz").json()["active_requests"]
                    self.max_active_requests = max(self.max_active_requests, active)
                    self.polls += 1
                except (httpx.HTTPError, KeyError, ValueError):
                    pass
                self._stop.wait(self.interval_seconds)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=10)


def run_level(base_url: str, cases: list[dict], concurrency: int, requests: int, tag: str) -> list[dict]:
    cap = get_settings().serving.max_output_tokens
    payloads = [{
        "request_id": f"{tag}_{index}", "text": cases[index % len(cases)]["text"],
        "task": cases[index % len(cases)]["task"], "max_output_tokens": cap,
    } for index in range(requests)]
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(lambda payload: stream_request(base_url, payload), payloads))
    for payload, row in zip(payloads, rows):
        row.update({"request_id": payload["request_id"], "task": payload["task"],
                    "input_sha256": sha256(payload["text"].encode("utf-8")).hexdigest(),
                    "concurrency": concurrency, "level_started": started})
    return rows


def summarize(rows: list[dict]) -> dict:
    completed = [row for row in rows if row["terminal_event"] == "completed"]
    wall = max(row["_ended"] for row in rows) - rows[0]["level_started"]
    latencies = [row["client_latency_seconds"] for row in completed]
    ttfts = [row["client_ttft_seconds"] for row in completed if row["client_ttft_seconds"]]
    queue_waits = [row["queue_seconds"] for row in completed if row["queue_seconds"] is not None]
    prompt_tokens = [row["prompt_tokens"] for row in rows if row.get("prompt_tokens") is not None]
    retries = sum(row["admission_429_retries"] for row in rows)
    return {
        "requests": len(rows), "completed": len(completed),
        "valid_json": sum(bool(row["valid_json"]) for row in completed),
        "errors": len(rows) - len(completed),
        "admission_429_retries": retries,
        "admission_429_retries_per_completed": retries / len(completed) if completed else None,
        "wall_seconds": wall,
        "requests_per_second": len(completed) / wall,
        "generated_tokens_per_second": sum(row["generated_tokens"] or 0 for row in completed) / wall,
        "latency_seconds": {"p50": percentile(latencies, 0.5), "p95": percentile(latencies, 0.95)},
        "ttft_seconds": {"p50": percentile(ttfts, 0.5), "p95": percentile(ttfts, 0.95)},
        # Server-side wait from admission to prefill; time spent retrying 429s is not in it.
        "queue_seconds": {"p50": percentile(queue_waits, 0.5), "p95": percentile(queue_waits, 0.95)},
        "prompt_tokens": {"min": min(prompt_tokens, default=None), "max": max(prompt_tokens, default=None)},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/development-v1.draft.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--batch-wait-ms", type=float, default=None)
    parser.add_argument("--max-batch-tokens", type=int, default=None,
                        help="admission budget override; default None uses config.py")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--requests", type=int, default=40, help="measured requests per concurrency level")
    args = parser.parse_args()
    wait_ms = args.batch_wait_ms if args.batch_wait_ms is not None else get_settings().serving.batch_wait_ms
    cases = workload(args.data)
    report = {
        "mode": MODE, "kind": "single_machine_cpu_http_benchmark_not_general_claim",
        "output_cap": get_settings().serving.max_output_tokens,
        "workload": {"source": str(args.data), "split": "validation", "cases": len(cases),
                     "requests_per_level": args.requests, "warmup_round": "one request per concurrency slot, unreported"},
        "environment": collect_environment(),
        "percentile_method": "nearest-rank (ceil(p*N)th sorted observation)",
        "latency_definition": "client wall time from HTTP POST to terminal SSE event",
        "throughput_definition": "completed requests (or generated tokens) / wall time of the concurrency level",
        "max_batch_tokens_override": args.max_batch_tokens,
        "max_active_requests_definition": "largest /readyz active_requests seen, polled every 0.5 s during the measured level",
        "runs": [],
    }
    raw_path = args.output.with_suffix(".jsonl")
    with raw_path.open("w", encoding="utf-8", newline="\n") as raw:
        for batch_size in args.batch_sizes:
            port = free_port()
            log_path = args.output.with_name(f"{args.output.stem}-server-b{batch_size}.log")
            process = start_server(port, batch_size, wait_ms, log_path, args.max_batch_tokens)
            base_url = f"http://127.0.0.1:{port}"
            try:
                versions = httpx.get(f"{base_url}/v1/versions", timeout=10, headers=KEY_HEADERS).json()
                ready = httpx.get(f"{base_url}/readyz", timeout=10).json()
                budget = ready["max_batch_tokens"]  # effective value the server reports
                for concurrency in args.concurrency:
                    run_level(base_url, cases, concurrency, concurrency, f"warm_b{batch_size}_c{concurrency}")
                    with ReadinessPoller(base_url) as poller:
                        rows = run_level(base_url, cases, concurrency, args.requests, f"b{batch_size}_c{concurrency}")
                    for row in rows:
                        raw.write(json.dumps({"mode": MODE, "max_batch_size": batch_size, "max_batch_tokens": budget,
                                              **{k: v for k, v in row.items() if not k.startswith("_")}}, ensure_ascii=False) + "\n")
                    summary = summarize(rows)
                    report["runs"].append({"max_batch_size": batch_size, "max_batch_tokens": budget, "batch_wait_ms": wait_ms,
                                           "concurrency": concurrency, "config_hash": versions.get("config_hash"),
                                           "max_active_requests": poller.max_active_requests, "readyz_polls": poller.polls,
                                           **summary})
                    print(json.dumps(report["runs"][-1]), flush=True)
            finally:
                process.terminate()
                process.wait(timeout=60)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"report written: {args.output}")


if __name__ == "__main__":
    main()
