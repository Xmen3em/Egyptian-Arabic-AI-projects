"""Measure one server process over HTTP: start-up time, memory, latency and throughput.

Starts the real server, sends reviewed validation tickets, and reads the memory of the whole process
tree, because a Windows virtual environment starts Python through a small launcher process. One
machine, one run: useful for comparing two settings here, not a general speed claim.
"""

import argparse
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

import httpx
import psutil

from egy_ticket_serving.config import get_settings
from evaluation.environment import collect_environment
from evaluation.run_benchmark import percentile
from evaluation.run_http_benchmark import KEY_HEADERS, SERVER_ENVIRONMENT, free_port, workload


TERMINAL = {"completed", "error", "cancelled"}


def server_command(port: int, server_args: Sequence[str]) -> list[str]:
    return [sys.executable, "-m", "egy_ticket_serving.server.app", "--port", str(port), *server_args]


def process_tree_memory(pid: int) -> dict:
    root = psutil.Process(pid)
    infos = [process.memory_info() for process in [root, *root.children(recursive=True)]]
    return {
        "processes": len(infos),
        "rss_mb": round(sum(info.rss for info in infos) / 2**20, 1),
        "peak_rss_mb": round(sum(getattr(info, "peak_wset", info.rss) for info in infos) / 2**20, 1),
    }


def start(port: int, server_args: Sequence[str], log_path: Path) -> tuple[subprocess.Popen, float]:
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(server_command(port, server_args), stdout=log, stderr=subprocess.STDOUT, env=SERVER_ENVIRONMENT)
    while time.perf_counter() - started < 300:
        if process.poll() is not None:
            raise RuntimeError(f"server exited early; see {log_path}")
        try:
            if httpx.get(f"http://127.0.0.1:{port}/readyz", timeout=2).status_code == 200:
                return process, time.perf_counter() - started
        except httpx.HTTPError:
            pass
        time.sleep(0.05)
    process.kill()
    raise RuntimeError("server did not become ready")


def send(client: httpx.Client, base_url: str, case: dict) -> dict:
    """Time from sending the request to its last event. A 429 is retried with the clock running."""
    started, terminal = time.perf_counter(), None
    while True:
        with client.stream("POST", f"{base_url}/v1/triage:stream", json=case) as response:
            if response.status_code == 429:
                response.read()
                time.sleep(0.02)
                continue
            event = None
            for line in response.iter_lines():
                if line.startswith("event: "):
                    event = line[7:]
                elif line.startswith("data: ") and event in TERMINAL:
                    terminal = event
        return {"ok": terminal == "completed", "seconds": time.perf_counter() - started}


def summarize(rows: Sequence[dict], wall_seconds: float) -> dict:
    seconds = [row["seconds"] for row in rows if row["ok"]]
    return {
        "requests": len(rows), "completed": len(seconds), "errors": len(rows) - len(seconds),
        "requests_per_second": round(len(seconds) / wall_seconds, 3),
        "latency_ms": {
            "p50": round(percentile(seconds, 0.5) * 1000, 2), "p95": round(percentile(seconds, 0.95) * 1000, 2),
            "max": round(max(seconds) * 1000, 2),
        } if seconds else None,
    }


def run_level(base_url: str, cases: Sequence[dict], concurrency: int) -> dict:
    local = threading.local()
    clients = []

    def connect() -> None:
        local.client = httpx.Client(timeout=600, headers=KEY_HEADERS)
        clients.append(local.client)

    with ThreadPoolExecutor(concurrency, initializer=connect) as pool:
        list(pool.map(lambda case: send(local.client, base_url, case), cases[:concurrency]))  # warm-up, not reported
        started = time.perf_counter()
        rows = list(pool.map(lambda case: send(local.client, base_url, case), cases))
        wall = time.perf_counter() - started
    for client in clients:
        client.close()
    return {"concurrency": concurrency, **summarize(rows, wall)}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/development-v3.json"))
    parser.add_argument("--label", required=True, help="Name of the measured setting, stored in the report.")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--requests", type=int, default=40, help="Measured requests per concurrency level.")
    parser.add_argument("--log", type=Path, required=True, help="Server log file.")
    parser.add_argument("--output", type=Path, required=True, help="New report; an existing file is refused.")
    parser.add_argument("server_args", nargs="*", help="Arguments for the server, after --.")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    cap = get_settings().serving.max_output_tokens
    cases = [case | {"max_output_tokens": cap} for case in workload(args.data)[:args.requests]]
    port = free_port()
    process, startup = start(port, args.server_args, args.log)
    base_url = f"http://127.0.0.1:{port}"
    try:
        versions = httpx.get(f"{base_url}/v1/versions", timeout=30, headers=KEY_HEADERS).json()
        idle = process_tree_memory(process.pid)
        levels = [run_level(base_url, cases, concurrency) for concurrency in args.concurrency]
        after = process_tree_memory(process.pid)
    finally:
        for child in psutil.Process(process.pid).children(recursive=True):
            child.terminate()
        process.terminate()
        process.wait(timeout=60)
    report = {
        "kind": "single_machine_single_run_not_general_claim", "label": args.label, "server_args": args.server_args,
        "label_model": versions.get("label_model", "prompt-v1"), "config_hash": versions.get("config_hash"),
        "workload": {"data": args.data.as_posix(), "split": "validation", "requests_per_level": len(cases)},
        "latency_definition": "client time from sending the request to its last event, on a reused connection",
        "startup_seconds": round(startup, 2), "memory_after_startup": idle, "memory_after_requests": after,
        "levels": levels, "environment": collect_environment(),
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(json.dumps({key: report[key] for key in ("label", "startup_seconds", "memory_after_startup", "memory_after_requests", "levels")}, indent=1))


if __name__ == "__main__":
    main()
