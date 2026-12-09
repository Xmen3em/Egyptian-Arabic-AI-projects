"""Process-isolated single-machine CPU serving baseline; not a speedup claim."""

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time

import psutil
import torch

from egy_ticket_serving.config import get_settings
from egy_ticket_serving.prompts import PARSER_VERSION, ROUTING_SYSTEM_SHA256, URGENCY_SYSTEM_SHA256
from egy_ticket_serving.runtime import load_runtime_config, read_yaml
from egy_ticket_serving.server.app import create_app, load_runtime_worker, runtime_config


GRID = {"prompt_lengths": [32, 128, 256], "output_budgets": [8, 32, 64], "concurrency": [1, 2, 4, 8]}
# The published 810-row baseline was measured single-row; the serving default is now 8 rows.
SINGLE_ROW = {"max_batch_rows": 1}


def pair_grid(config: dict) -> list[dict]:
    return [
        {"prompt_length": length, "output_budget": budget}
        for length in config["prompt_lengths"] for budget in config["output_budgets"]
    ]


def configurations(config: dict) -> list[dict]:
    for field, expected in GRID.items():
        if config.get(field) != expected:
            raise ValueError(f"frozen benchmark {field} must be {expected}")
    if config.get("cold_start_separate", True) is not True:
        raise ValueError("benchmark requires separate cold start")
    if config.get("repetitions") != 5:
        raise ValueError("frozen benchmark repetitions must be 5")
    pairs = pair_grid(config)
    return [
        {**pair, "concurrency": concurrency, "pair_order": "reverse" if index % 2 else "forward"}
        for index, concurrency in enumerate(config["concurrency"])
        for pair in (list(reversed(pairs)) if index % 2 else pairs)
    ]


def repetition_order(repetition: int) -> str:
    """Pair order varies between fixed-cell processes, never mid-child."""
    return "reverse" if repetition % 2 else "forward"


def synthetic_ticket(tokenizer, length: int, seed: int, max_input_characters: int | None = None) -> str:
    if max_input_characters is None:
        max_input_characters = get_settings().serving.max_input_characters
    digits = [tokenizer.encode(str(digit), add_special_tokens=False)[0] for digit in range(10)]
    ids = [digits[(index + seed) % len(digits)] for index in range(length)]
    text = tokenizer.decode(ids, skip_special_tokens=False)
    actual = len(tokenizer.encode(text, add_special_tokens=False))
    if actual != length:
        raise ValueError(f"synthetic ticket length {actual} does not equal requested {length}")
    if len(text) > max_input_characters:
        raise ValueError("synthetic ticket exceeds the configured character limit")
    return text


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def aggregate(rows: list[dict], identity: dict | None = None, expected_cells: int = 1) -> dict:
    groups = {}
    for row in rows:
        if row.get("warmup"):
            continue
        key = (row["prompt_length"], row["output_budget"], row["concurrency"])
        groups.setdefault(key, []).append(row)
    if len(groups) != expected_cells or any(
        len(group) != group[0]["concurrency"] * 5 or len({row["repetition"] for row in group}) != 5
        for group in groups.values()
    ):
        raise ValueError("incomplete benchmark grid or repetitions")
    summaries = []
    for (length, budget, concurrency), group in sorted(groups.items()):
        elapsed_by_repetition = {row["repetition"]: row["offered_load_seconds"] for row in group}
        if len(elapsed_by_repetition) != 5:
            raise ValueError("each repetition must have one offered-load elapsed measurement")
        generated = sum(row["generated_tokens"] for row in group)
        total_elapsed = sum(elapsed_by_repetition.values())
        completed = sum(row["error"] is None for row in group)
        summaries.append({
            "prompt_length": length, "output_budget": budget, "concurrency": concurrency,
            "requests": len(group), "completed_requests": completed,
            "errors": len(group) - completed, "generated_tokens": generated,
            "latency_seconds": {name: percentile([row["total_seconds"] for row in group], fraction) for name, fraction in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99))},
            "queue_seconds": {name: percentile([row["queue_seconds"] for row in group], fraction) for name, fraction in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99))},
            "prefill_seconds": {name: percentile([row["prefill_seconds"] for row in group], fraction) for name, fraction in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99))},
            "tokens_per_second": generated / total_elapsed,
            "requests_per_second": completed / total_elapsed,
            "sampled_process_rss_bytes": max(row["process_rss_bytes"] for row in group),
            "cold_start_seconds": group[0]["cold_start_seconds"],
            "repetitions": 5,
        })
    return {
        "kind": "single_machine_cpu_baseline_not_speedup_claim", "identity": identity or {},
        "percentile_method": "nearest-rank (ceil(p*N)th sorted observation)",
        "rate_definition": "sum generated tokens or completed requests divided by sum offered-load elapsed seconds",
        "rss_definition": "sampled process RSS, not peak or KV-cache-only memory",
        "configurations": summaries,
    }


def _events(response) -> list[dict]:
    events = []
    for block in response.text.strip().split("\n\n"):
        if not block.startswith("event:"):
            continue
        event_line, data_line = block.splitlines()
        events.append({"event": event_line[7:], "data": json.loads(data_line[6:])})
    return events


def _request(client, payload: dict, metadata: dict) -> dict:
    response = client.post("/v1/triage:stream", json=payload)
    events = _events(response)
    prompt_tokens = next((event["data"].get("prompt_tokens") for event in events if event["event"] == "prefill_started"), None)
    terminal = next((event["data"] for event in reversed(events) if event["event"] in {"completed", "error", "cancelled"}), None)
    if response.status_code != 200 or terminal is None:
        raise RuntimeError(f"request failed HTTP {response.status_code}: {response.text[:200]}")
    return {
        **metadata, "request_id": payload["request_id"], "prompt_tokens": prompt_tokens,
        "generated_tokens": terminal.get("generated_tokens"),
        "queue_seconds": terminal.get("queue_seconds"), "prefill_seconds": terminal.get("prefill_seconds"),
        "ttft_seconds": terminal.get("ttft_seconds"), "total_seconds": terminal.get("total_seconds"),
        "stop_reason": terminal.get("stop_reason"), "error": terminal.get("error_code"),
    }


def request_payloads(args, tokenizer, tasks: tuple[str, str]) -> list[dict]:
    return [{
        "request_id": f"bench_{args.prompt_length}_{args.output_budget}_{args.concurrency}_{args.repetition}_{index}_{int(args.warmup)}",
        "text": synthetic_ticket(tokenizer, args.prompt_length, index, args.max_input_characters),
        "task": tasks[index % 2], "adapter_id": "base",
        "max_output_tokens": args.output_budget, "policy_version": "1.0.0",
    } for index in range(args.concurrency)]


def request_metadata(args, worker, tasks: tuple[str, str]) -> dict:
    return {
        "prompt_length": args.prompt_length, "output_budget": args.output_budget,
        "concurrency": args.concurrency, "repetition": args.repetition,
        "warmup": args.warmup, "cold_start_seconds": worker.cold_start_seconds,
        "pair_order": args.pair_order, "task_order": tasks,
        "torch_num_threads": torch.get_num_threads(),
        "attn_implementation": worker.model.config._attn_implementation,
        "model_revision": worker.model_manifest["revision"],
        "process_rss_bytes": psutil.Process().memory_info().rss,
    }


def measure_repetition(client, args, worker, output) -> None:
    tasks = ("routing", "urgency") if args.repetition % 2 == 0 else ("urgency", "routing")
    payloads = request_payloads(args, worker.tokenizer, tasks)
    metadata = request_metadata(args, worker, tasks)
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(lambda payload: _request(client, payload, metadata), payloads))
    elapsed = time.perf_counter() - started
    for request_result in results:
        request_result["offered_load_seconds"] = elapsed
        request_result["requested_prompt_tokens"] = args.prompt_length
        if request_result["prompt_tokens"] is None:
            raise RuntimeError("prefill did not report actual rendered prompt length")
        output.write(json.dumps(request_result) + "\n")
        output.flush()


def run_child(args, output) -> None:
    from fastapi.testclient import TestClient
    runtime = load_runtime_config(args.runtime_config)
    args.max_input_characters = runtime.max_input_characters
    measured_runtime = runtime.model_copy(update={"max_output_tokens": max(runtime.max_output_tokens, args.output_budget)})
    worker = load_runtime_worker(args.runtime_config, args.prompt_config, runtime_overrides=SINGLE_ROW)
    worker.max_output_tokens = measured_runtime.max_output_tokens
    # Give the worker the file's config so create_app's equality guard compares equal. The
    # measured cap and the single-row ceiling live on the worker's own attributes, which it
    # reads instead of self.runtime.
    worker.runtime = runtime
    app = create_app(worker, args.runtime_config, args.prompt_config)
    with TestClient(app) as client:
        for warmup in (True, False):
            repetitions = [0] if warmup else list(range(args.repetitions))
            for repetition in repetitions:
                args.repetition = repetition
                args.warmup = warmup
                measure_repetition(client, args, worker, output)


def identity(config_path: Path, runtime_path: Path, prompt_path: Path) -> dict:
    manifest_path = runtime_path.parent / "model-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    file_hashes = manifest["file_sha256"]
    return {
        "config_sha256": sha256(config_path.read_bytes()).hexdigest(),
        "runtime_config_sha256": sha256(runtime_path.read_bytes()).hexdigest(),
        "prompt_config_sha256": sha256(prompt_path.read_bytes()).hexdigest(),
        "parser_version": PARSER_VERSION,
        "routing_system_sha256": ROUTING_SYSTEM_SHA256, "urgency_system_sha256": URGENCY_SYSTEM_SHA256,
        "model_id": manifest["model_id"], "model_revision": manifest["revision"],
        "model_manifest_sha256": sha256(manifest_path.read_bytes()).hexdigest(),
        "model_file_sha256": file_hashes,
        "tokenizer_sha256": {name: file_hashes[name] for name in ("tokenizer.json", "tokenizer_config.json")},
        "attn_implementation": "eager", "torch_num_threads": load_runtime_config(runtime_path).torch_num_threads,
        "measured_output_budgets_include_runtime_override_to": max(GRID["output_budgets"]),
        "max_batch_rows": runtime_config(runtime_path, SINGLE_ROW).max_batch_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/workloads-v1.yaml"))
    parser.add_argument("--runtime-config", type=Path, default=Path("configs/runtime-v1.yaml"))
    parser.add_argument("--prompt-config", type=Path, default=Path("configs/prompts-v1.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aggregate-output", type=Path)
    parser.add_argument("--prompt-length", type=int)
    parser.add_argument("--output-budget", type=int)
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--pair-order", choices=("forward", "reverse"))
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    config = read_yaml(args.config)
    cells = configurations(config)
    if args.repetitions != 5:
        raise ValueError("exactly five repetitions are required")
    if args.child:
        selected_cells = [cell for cell in cells if (args.prompt_length, args.output_budget, args.concurrency) == (cell["prompt_length"], cell["output_budget"], cell["concurrency"])]
        if len(selected_cells) != 1:
            raise ValueError("child must select exactly one frozen grid cell")
        if args.pair_order not in (None, selected_cells[0]["pair_order"]):
            raise ValueError("child pair order must match the frozen matrix")
        args.pair_order = selected_cells[0]["pair_order"]
        with args.output.open("w", encoding="utf-8", newline="\n") as output:
            run_child(args, output)
        return
    if args.aggregate_output is None:
        raise ValueError("parent requires --aggregate-output")
    work_dir = args.output.parent / ".benchmark-work-v1"
    work_dir.mkdir(exist_ok=True)
    raw_rows = []
    for index, cell in enumerate(cells):
        cell_path = work_dir / f"cell-{index:02d}.jsonl"
        log_path = work_dir / f"cell-{index:02d}.log"
        command = [sys.executable, "-m", "evaluation.run_benchmark", "--config", str(args.config), "--runtime-config", str(args.runtime_config), "--prompt-config", str(args.prompt_config), "--output", str(cell_path), "--prompt-length", str(cell["prompt_length"]), "--output-budget", str(cell["output_budget"]), "--concurrency", str(cell["concurrency"]), "--child"]
        with log_path.open("w", encoding="utf-8") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        cell_rows = [json.loads(line) for line in cell_path.read_text(encoding="utf-8").splitlines()]
        expected = cell["concurrency"] * 6
        if len(cell_rows) != expected or sum(not row["warmup"] for row in cell_rows) != cell["concurrency"] * 5:
            raise ValueError(f"incomplete child process for {cell}")
        raw_rows.extend(cell_rows)
        print(f"completed cell {index + 1}/36 {cell}", flush=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as output:
        for row in raw_rows:
            output.write(json.dumps(row) + "\n")
    report = aggregate(raw_rows, {**identity(args.config, args.runtime_config, args.prompt_config), "cell_order": cells}, expected_cells=36)
    args.aggregate_output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"completed benchmark: {len(raw_rows)} raw rows including warmups; 36 configurations")


if __name__ == "__main__":
    main()
