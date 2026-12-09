"""Rendered prompt lengths for the prompts this service actually sends.

Renders every reviewed validation ticket for both tasks through the worker's own path
(``render_prompt`` with the four reviewed demonstrations for ``few_shot``, then the
tokenizer call ``GenerationWorker.submit`` makes) with the pinned tokenizer, and reports
n/min/p50/p95/max per candidate. It also renders two synthetic tickets of exactly the
input cap (500 characters) per task:

- ``synthetic_x``: ``"x" * 500``, the convention of ``runtime.measure_prompt_lengths``.
  Runs of one Latin letter merge into few tokens, so this understates Arabic tickets.
- ``synthetic_arabic``: the reviewed validation ticket texts joined with spaces and cut to
  500 characters, i.e. realistic Egyptian Arabic at the input cap.

The deployed candidate is read from ``configs/runtime-v1.yaml``. Admission sizing uses
these numbers; this script does not change any setting.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from transformers import AutoTokenizer

from egy_ticket_serving.config import get_settings
from egy_ticket_serving.contracts.api import TriageRequest
from egy_ticket_serving.contracts.dataset import Split
from egy_ticket_serving.datasets.manifest import eligible_records, load_records
from egy_ticket_serving.prompts import render_prompt
from egy_ticket_serving.runtime import load_demonstrations, load_runtime_config
from evaluation.run_benchmark import percentile

TASKS = ("routing", "urgency")
CANDIDATES = ("zero_shot", "few_shot")


def prompt_tokens(tokenizer, task: str, text: str, demonstrations) -> int:
    # Same validation, rendering and tokenizer call as GenerationWorker.submit.
    request = TriageRequest(text=text, task=task)
    prompt = render_prompt(tokenizer, request.task, request.text, demonstrations)
    return int(tokenizer(prompt, return_tensors="pt", add_special_tokens=False, truncation=False)["input_ids"].shape[1])


def stats(values: list[int]) -> dict:
    return {"n": len(values), "min": min(values), "p50": percentile(values, 0.50),
            "p95": percentile(values, 0.95), "max": max(values)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("artifacts/public/prompt-lengths-v1.json"))
    parser.add_argument("--data", type=Path, default=Path("data/development-v1.draft.json"))
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    args = parser.parse_args()
    settings = get_settings()
    pinned = settings.model
    runtime = load_runtime_config(args.configs / "runtime-v1.yaml")
    tokenizer = AutoTokenizer.from_pretrained(pinned.model_id, revision=pinned.revision, trust_remote_code=False, local_files_only=True)
    demonstrations = load_demonstrations(args.data, args.configs, Path("artifacts/public/development-manifest-v1.json"))
    records = eligible_records(load_records(args.data), Split.VALIDATION)
    cap = settings.serving.max_input_characters
    synthetic = {
        "synthetic_x": "x" * cap,
        "synthetic_arabic": " ".join(record.text for record in records)[:cap],
    }
    assert all(len(text) == cap for text in synthetic.values())

    report = {
        "kind": "rendered_prompt_lengths", "model_id": pinned.model_id, "model_revision": pinned.revision,
        "deployed_candidate": runtime.prompt_candidate, "max_input_characters": cap,
        "max_prompt_tokens": settings.serving.max_prompt_tokens, "max_output_tokens": settings.serving.max_output_tokens,
        "data_sha256": sha256(args.data.read_bytes()).hexdigest(),
        "validation_tickets": len(records), "demonstration_ids": [record.scenario_id for record in demonstrations],
        "candidates": {},
    }
    for candidate in CANDIDATES:
        demos = demonstrations if candidate == "few_shot" else ()
        per_task = {task: [prompt_tokens(tokenizer, task, record.text, demos) for record in records] for task in TASKS}
        report["candidates"][candidate] = {
            "validation_all": stats(per_task["routing"] + per_task["urgency"]),
            "validation_by_task": {task: stats(values) for task, values in per_task.items()},
            "synthetic_500_chars": {name: {task: prompt_tokens(tokenizer, task, text, demos) for task in TASKS}
                                    for name, text in synthetic.items()},
        }

    header = f"{'candidate':<10} {'set':<22} {'n':>3} {'min':>5} {'p50':>5} {'p95':>5} {'max':>5}"
    print(f"deployed candidate: {runtime.prompt_candidate}")
    print(header)
    print("-" * len(header))
    for candidate, block in report["candidates"].items():
        rows = [("validation (both)", block["validation_all"])] + [(f"validation {task}", s) for task, s in block["validation_by_task"].items()]
        for label, s in rows:
            print(f"{candidate:<10} {label:<22} {s['n']:>3} {s['min']:>5} {s['p50']:>5} {s['p95']:>5} {s['max']:>5}")
        for name, by_task in block["synthetic_500_chars"].items():
            print(f"{candidate:<10} {name + ' (500 ch)':<22} {'':>3} routing={by_task['routing']} urgency={by_task['urgency']}")
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"report written: {args.output}")


if __name__ == "__main__":
    main()
