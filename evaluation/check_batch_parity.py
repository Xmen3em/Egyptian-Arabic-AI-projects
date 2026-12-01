"""Batch-size parity on the 80-case validation set through the real worker.

For each prompt candidate (zero-shot, few-shot) every reviewed validation ticket is
sent for both tasks to a worker with ``max_batch_rows=1`` and to one with
``max_batch_rows=N``; constrained outputs must be identical, and are also compared
with the committed Transformers-generate evidence (prompt-validation-v2.jsonl).

The admission token budget is raised for this check only, so that few-shot prompts
(~450 tokens) can actually share a batch; it does not change decoding.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time

from egy_ticket_serving.config import get_settings
from egy_ticket_serving.contracts.api import AdmissionError, TriageRequest
from egy_ticket_serving.contracts.dataset import Split
from egy_ticket_serving.datasets.manifest import eligible_records, load_records
from egy_ticket_serving.engine import batched
from egy_ticket_serving.engine.constraints import CanonicalOutputTrie
from egy_ticket_serving.runtime import load_demonstrations, load_runtime_config
from egy_ticket_serving.server.app import load_runtime_worker
from egy_ticket_serving.server.worker import GenerationWorker


def observe_batch_sizes():
    sizes = []
    original = batched.prefill

    def recording(model, input_ids, attention_mask, with_timing=False):
        sizes.append(int(input_ids.shape[0]))
        return original(model, input_ids, attention_mask, with_timing=with_timing)

    batched.prefill = recording
    return sizes


def serve_all(worker, cases, concurrency) -> dict:
    def call(case):
        key, task, text = case
        while True:
            try:
                request_id = worker.submit(TriageRequest(request_id=key, text=text, task=task, max_output_tokens=get_settings().serving.max_output_tokens))
                break
            except AdmissionError as exc:
                if exc.code not in {"context_budget_exceeded", "queue_full"}:
                    raise
                time.sleep(0.05)
        terminal = list(worker.events(request_id))[-1]
        return key, {"event": terminal.event, "raw_text": terminal.raw_text, "valid_json": terminal.valid_json,
                     "generated_tokens": terminal.generated_tokens, "stop_reason": terminal.stop_reason, "error": terminal.message}

    worker.start()
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            return dict(pool.map(call, cases))
    finally:
        worker.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--data", type=Path, default=Path("data/development-v1.draft.json"))
    args = parser.parse_args()
    root = Path("configs")
    base = load_runtime_worker(root / "runtime-v1.yaml", root / "prompts-v1.yaml")
    records = eligible_records(load_records(args.data), Split.VALIDATION)
    reference = {
        (row["candidate"], row["scenario_id"], row["task"]): row["raw_text"]
        for row in map(json.loads, Path("artifacts/public/prompt-validation-v2.jsonl").read_text(encoding="utf-8").splitlines())
    }
    demonstrations = load_demonstrations(args.data, root, Path("artifacts/public/development-manifest-v1.json"))
    sizes = observe_batch_sizes()
    budget = args.batch_size * (get_settings().serving.max_prompt_tokens + get_settings().serving.max_output_tokens)
    results = {}
    for candidate in ("zero_shot", "few_shot"):
        cases = [(f"{candidate}--{record.scenario_id}--{task}", task, record.text) for record in records for task in ("routing", "urgency")]
        for batch_size in (1, args.batch_size):
            runtime = load_runtime_config(root / "runtime-v1.yaml").model_copy(update={
                "prompt_candidate": candidate, "max_batch_rows": batch_size, "max_batch_tokens": budget,
            })
            worker = GenerationWorker(base.model, base.tokenizer, runtime, demonstrations=demonstrations if candidate == "few_shot" else (),
                                      trie_factory=CanonicalOutputTrie)
            sizes.clear()
            started = time.perf_counter()
            outputs = serve_all(worker, cases, concurrency=max(batch_size, 1) * 2)
            results[(candidate, batch_size)] = {"outputs": outputs, "seconds": time.perf_counter() - started, "batch_sizes": list(sizes)}
            print(f"{candidate} batch={batch_size} seconds={results[(candidate, batch_size)]['seconds']:.1f} observed_batch_sizes={sorted(set(sizes))}", flush=True)
    summary = []
    mismatches = []
    for candidate in ("zero_shot", "few_shot"):
        single = results[(candidate, 1)]["outputs"]
        batched_out = results[(candidate, args.batch_size)]["outputs"]
        for key in single:
            _, scenario_id, task = key.split("--")
            same = single[key]["raw_text"] == batched_out[key]["raw_text"]
            matches_reference = single[key]["raw_text"] == reference[(candidate, scenario_id, task)]
            if not same or not matches_reference:
                mismatches.append({"key": key, "batch_1": single[key]["raw_text"], f"batch_{args.batch_size}": batched_out[key]["raw_text"],
                                   "generate_reference": reference[(candidate, scenario_id, task)]})
        summary.append({
            "candidate": candidate, "cases": len(single),
            "batch_1_valid": sum(row["valid_json"] is True for row in single.values()),
            f"batch_{args.batch_size}_valid": sum(row["valid_json"] is True for row in batched_out.values()),
            "identical_batch_1_vs_n": sum(single[key]["raw_text"] == batched_out[key]["raw_text"] for key in single),
            "identical_batch_1_vs_generate_reference": sum(single[key]["raw_text"] == reference[(candidate, *key.split("--")[1:])] for key in single),
            "observed_batch_sizes_n": sorted(set(results[(candidate, args.batch_size)]["batch_sizes"])),
            "seconds": {"batch_1": results[(candidate, 1)]["seconds"], f"batch_{args.batch_size}": results[(candidate, args.batch_size)]["seconds"]},
        })
    report = {
        "kind": "batch_size_parity_check_not_benchmark", "batch_size": args.batch_size,
        "admission_budget_tokens": budget, "output_cap": get_settings().serving.max_output_tokens,
        "data_sha256": sha256(args.data.read_bytes()).hexdigest(), "summary": summary, "mismatches": mismatches,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"mismatches={len(mismatches)} report written: {args.output}")


if __name__ == "__main__":
    main()
