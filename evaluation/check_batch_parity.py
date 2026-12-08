"""Batch-size parity on the 80-case validation set through the real worker.

For each prompt candidate (zero-shot, few-shot) every reviewed validation ticket is
sent for both tasks to a worker with ``max_batch_rows=1`` and to one with
``max_batch_rows=N``; constrained outputs must be identical, and are also compared
with the committed Transformers-generate evidence (prompt-validation-v2.jsonl).

The admission token budget is the configured ``max_batch_tokens`` unless
``--admission-budget`` raises it (e.g. 8 x (768 + 24) = 6336 so few-shot prompts can
share a batch); it limits how many rows are admitted together, never decoding.
Each run's ``stop_reason`` counts are reported, so a request truncated at the output
cap (``max_new_tokens``) is visible.
"""

import argparse
from collections import Counter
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


def stop_reason_counts(outputs: dict) -> dict:
    return dict(sorted(Counter(str(row["stop_reason"]) for row in outputs.values()).items()))


def resolve_budget(admission_budget: int | None) -> int:
    """None means the configured production budget (config.py max_batch_tokens)."""
    return admission_budget if admission_budget is not None else get_settings().serving.max_batch_tokens


MODEL_MANIFEST = Path("configs/model-manifest.json")
ENVIRONMENT_RECORD = Path("artifacts/public/environment-v1.json")


def run_identity(manifest_path: Path = MODEL_MANIFEST, environment_path: Path = ENVIRONMENT_RECORD) -> dict:
    """Model and environment identity, read from the repo's pinned records."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    environment = json.loads(environment_path.read_text(encoding="utf-8"))
    return {
        "model_id": manifest["model_id"],
        "model_revision": manifest["revision"],
        "model_manifest": manifest_path.as_posix(),
        "model_file_sha256": manifest["file_sha256"],
        "environment": {
            "python": environment["python"],
            "torch": environment["packages"]["torch"],
            "transformers": environment["packages"]["transformers"],
            "dtype": environment["dtype"],
            "device": environment["device"],
            "attn_implementation": environment["attn_implementation"],
            "torch_num_threads": environment["torch_num_threads"],
        },
    }


def build_report(*, batch_size: int, budget: int, explicit_budget: bool, data_path: Path,
                 summary: list, mismatches: list) -> dict:
    return {
        "kind": "batch_size_parity_check_not_benchmark", "batch_size": batch_size,
        "admission_budget_tokens": budget,
        "admission_budget_source": "--admission-budget" if explicit_budget else "config.py max_batch_tokens",
        "output_cap": get_settings().serving.max_output_tokens,
        "data_sha256": sha256(data_path.read_bytes()).hexdigest(),
        **run_identity(),
        "summary": summary, "mismatches": mismatches,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--data", type=Path, default=Path("data/development-v1.draft.json"))
    parser.add_argument("--admission-budget", type=int, default=None,
                        help="max_batch_tokens for this check; default None uses config.py")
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
    budget = resolve_budget(args.admission_budget)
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
            "stop_reasons": {"batch_1": stop_reason_counts(single),
                             f"batch_{args.batch_size}": stop_reason_counts(batched_out)},
            "seconds": {"batch_1": results[(candidate, 1)]["seconds"], f"batch_{args.batch_size}": results[(candidate, args.batch_size)]["seconds"]},
        })
    report = build_report(batch_size=args.batch_size, budget=budget, explicit_budget=args.admission_budget is not None,
                          data_path=args.data, summary=summary, mismatches=mismatches)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"mismatches={len(mismatches)} report written: {args.output}")


if __name__ == "__main__":
    main()
