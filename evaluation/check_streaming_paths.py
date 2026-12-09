"""Streaming smoke v5: the longest canonical outputs through the real app/worker/SSE path.

Two passes, both at the production output cap from config.py (no override):

* ``real``: the pinned model serves every reviewed validation ticket for both tasks
  through FastAPI + the generation worker + SSE (in-process TestClient, as in v4).
  Reports valid/total, the output-length distribution, and any truncation.
* ``scripted``: a scripted model forces each of the 40 allowed canonical outputs once
  through the same app, real tokenizer, real constraint tries, parser, and SSE text
  reconstruction, so the 19-token paths are exercised even if the model never picks them.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import torch

from egy_ticket_serving.config import get_settings
from egy_ticket_serving.contracts.dataset import Split
from egy_ticket_serving.datasets.manifest import eligible_records, load_records
from egy_ticket_serving.engine.constraints import canonical_outputs
from egy_ticket_serving.runtime import load_runtime_config
from egy_ticket_serving.server.app import create_app, load_runtime_worker
from egy_ticket_serving.server.worker import GenerationWorker
from evaluation.check_streaming import parse_sse, validate_stream_events


VOCABULARY = 151936
# Smoke v5 was measured single-row; the serving default is now 8 rows.
SINGLE_ROW = {"max_batch_rows": 1}


class ScriptedModel:
    """Cache-compatible stub whose greedy choice is the next token of ``target``, then EOS."""

    def __init__(self, target: list[int], prefer_invalid: bool = False):
        from transformers import AutoConfig
        pinned = get_settings().model
        self.config = AutoConfig.from_pretrained(pinned.model_id, revision=pinned.revision, local_files_only=True)
        self.config._attn_implementation = "eager"
        self.target = list(target)
        self.prefer_invalid = prefer_invalid
        self.step = 0

    def __call__(self, **kwargs):
        from transformers.cache_utils import DynamicCache
        input_ids = kwargs["input_ids"]
        if input_ids.shape[1] > 1:
            self.step = 0
        else:
            self.step += 1
        cache = kwargs["cache"] or DynamicCache(config=self.config)
        logits = torch.full((input_ids.shape[0], 1, VOCABULARY), -1000.0)
        token = self.target[self.step] if self.step < len(self.target) else get_settings().model.eos_token_ids[0]
        logits[:, 0, token] = 1000.0
        if self.prefer_invalid:
            logits[:, 0, 0] = 2000.0
        return SimpleNamespace(logits=logits, cache=cache)


def _post(client, request_id: str, task: str, text: str) -> dict:
    cap = get_settings().serving.max_output_tokens
    response = client.post("/v1/triage:stream", json={"request_id": request_id, "text": text, "task": task, "max_output_tokens": cap})
    events = parse_sse(response.text)
    validate_stream_events(events)
    terminal = events[-1]
    data = terminal["data"]
    return {
        "http_status": response.status_code, "terminal": terminal["event"],
        "valid_json": data.get("valid_json"), "stop_reason": data.get("stop_reason"),
        "generated_tokens": data.get("generated_tokens"), "raw_text": data.get("raw_text"),
        "streamed_text": "".join(event["data"].get("text", "") for event in events if event["event"] == "token"),
        "error_code": data.get("error_code"), "error_message": data.get("message"),
    }


def run_scripted_outputs(tokenizer, runtime_path: Path, prompts_path: Path, only=None, model=None) -> list[dict]:
    runtime = load_runtime_config(runtime_path)
    targets = only or [(task, text) for task in ("routing", "urgency") for text in canonical_outputs(task)]
    model = model or ScriptedModel([])
    worker = GenerationWorker(model, tokenizer, runtime.model_copy(update=SINGLE_ROW))
    # The file's config for create_app's equality guard; the worker keeps the 1-row ceiling
    # it captured at construction and never re-reads it from self.runtime.
    worker.runtime = runtime
    records = []
    with TestClient(create_app(worker, runtime_path, prompts_path)) as client:
        for index, (task, text) in enumerate(targets):
            target_ids = tokenizer.encode(text, add_special_tokens=False)
            model.target = target_ids
            record = _post(client, f"scripted_{index}", task, "synthetic scripted-output ticket")
            records.append({"task": task, "target": text, "target_tokens": len(target_ids), **record})
    return records


def run_real_validation(data_path: Path, runtime_path: Path, prompts_path: Path) -> list[dict]:
    records = eligible_records(load_records(data_path), Split.VALIDATION)
    worker = load_runtime_worker(runtime_path, prompts_path, runtime_overrides=SINGLE_ROW)
    # Same handoff as the scripted pass: equal configs for create_app, 1-row worker.
    worker.runtime = load_runtime_config(runtime_path)
    results = []
    with TestClient(create_app(worker, runtime_path, prompts_path)) as client:
        for record in records:
            for task in ("routing", "urgency"):
                result = _post(client, f"real_{record.scenario_id}_{task}", task, record.text)
                results.append({
                    "scenario_id": record.scenario_id, "task": task,
                    "input_sha256": sha256(record.text.encode("utf-8")).hexdigest(),
                    "output_tokens": len(worker.tokenizer.encode(result["raw_text"] or "", add_special_tokens=False)),
                    **{key: value for key, value in result.items() if key != "streamed_text"},
                })
    return results


def summarize(rows: list[dict], length_key: str) -> dict:
    cap = get_settings().serving.max_output_tokens
    return {
        "total": len(rows),
        "completed": sum(row["terminal"] == "completed" for row in rows),
        "valid_json": sum(row["valid_json"] is True for row in rows),
        "stopped_at_cap_max_new_tokens": sum(row["stop_reason"] == "max_new_tokens" for row in rows),
        "max_output_tokens_observed": max(row[length_key] for row in rows),
        "output_token_histogram": dict(sorted(Counter(row[length_key] for row in rows).items())),
        "cap": cap,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/development-v1.draft.json"))
    args = parser.parse_args()
    runtime_path, prompts_path = Path("configs/runtime-v1.yaml"), Path("configs/prompts-v1.yaml")
    real = run_real_validation(args.data, runtime_path, prompts_path)
    from transformers import AutoTokenizer
    pinned = get_settings().model
    tokenizer = AutoTokenizer.from_pretrained(pinned.model_id, revision=pinned.revision, local_files_only=True, trust_remote_code=False)
    scripted = run_scripted_outputs(tokenizer, runtime_path, prompts_path)
    report = {
        "kind": "local_real_model_sse_smoke_v5_not_benchmark",
        "path": "FastAPI app + GenerationWorker + SSE via in-process TestClient (same harness as v4)",
        "model_revision": pinned.revision,
        "max_batch_rows": SINGLE_ROW["max_batch_rows"],
        "real_model": {"summary": summarize(real, "output_tokens"), "requests": real},
        "scripted_all_allowed_outputs": {
            "summary": summarize(scripted, "target_tokens"),
            "requests": [{key: value for key, value in row.items() if key != "streamed_text"} | {"streamed_matches_raw": row["streamed_text"] == row["raw_text"]} for row in scripted],
        },
        "notes": [
            "Inputs are reviewed synthetic validation tickets; only their sha256 is stored.",
            "Scripted pass replaces only the model; tokenizer, tries, worker, parser, and SSE are real.",
        ],
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name in ("real_model", "scripted_all_allowed_outputs"):
        print(name, json.dumps(report[name]["summary"]))
    print(f"report written: {args.output}")


if __name__ == "__main__":
    main()
