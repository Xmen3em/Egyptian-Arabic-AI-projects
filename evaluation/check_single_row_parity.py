"""Compare cached decoding with the one-row scheduler; max rows 1 is not batching."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import yaml

from egy_ticket_serving.contracts.api import TriageRequest
from egy_ticket_serving.engine.batch import BatchState
from egy_ticket_serving.engine.cached import decode_cached
from egy_ticket_serving.engine.generation import DecodeConfig
from evaluation.check_generation_parity import (
    GenerationParityConfig, build_generation_report, tokenize_case,
)
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch


def compare_one_row(model, input_ids, attention_mask, config: DecodeConfig) -> dict:
    reference = decode_cached(model, input_ids, attention_mask, config)
    triage = TriageRequest(
        request_id="single_row_parity", text="synthetic parity fixture", task="routing",
        max_output_tokens=config.max_new_tokens,
    )
    batch = BatchState(max_batch_rows=1, max_batch_tokens=input_ids.shape[1] + config.max_new_tokens)
    batch.admit(triage, input_ids, attention_mask)
    scheduled = batch.decode_one(model)
    return {
        "cached_tokens": reference.token_ids, "single_row_tokens": scheduled.token_ids,
        "cached_stop_reason": reference.stop_reason, "single_row_stop_reason": scheduled.stop_reason,
        "cached_forward_count": reference.forward_count, "single_row_forward_count": scheduled.forward_count,
        "sequence_parity": reference.token_ids == scheduled.token_ids,
        "stop_reason_parity": reference.stop_reason == scheduled.stop_reason,
        "forward_count_parity": reference.forward_count == scheduled.forward_count,
        "retired_cache_empty": batch.cache is None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = GenerationParityConfig.model_validate(yaml.safe_load(args.config.read_text(encoding="utf-8")))
    root = args.config.parent.parent
    report = build_generation_report(config, args.config, args.config.parent / "model-manifest.json", root)
    report["kind"] = "single_row_scheduler_parity_not_batching"
    report["max_batch_rows"] = 1
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_id, revision=config.revision, local_files_only=True, trust_remote_code=False,
    )
    model = AutoModelForCausalLM.from_pretrained(
        config.model_id, revision=config.revision, dtype=torch.float32,
        attn_implementation=config.attn_implementation, local_files_only=True, trust_remote_code=False,
    ).to(config.device).eval()
    decode_config = DecodeConfig(max_new_tokens=config.max_new_tokens)
    for case in config.cases:
        torch.manual_seed(config.seed)
        prompt, inputs = tokenize_case(tokenizer, case, decode_config, config.max_prompt_tokens)
        comparison = compare_one_row(model, inputs["input_ids"], inputs["attention_mask"], decode_config)
        comparison.update({
            "id": case.id, "task": case.task, "left_pad_tokens": case.left_pad_tokens,
            "prompt_tokens": inputs["input_ids"].shape[1],
            "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest(),
        })
        report["records"].append(comparison)
        print(f"{case.id}: parity={comparison['sequence_parity'] and comparison['stop_reason_parity']}", flush=True)
    report["config_sha256"] = sha256(args.config.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    failures = [record["id"] for record in report["records"] if not all(record[field] for field in ("sequence_parity", "stop_reason_parity", "forward_count_parity", "retired_cache_empty"))]
    print(f"cases={len(report['records'])} parity={len(report['records']) - len(failures)}")
    if len(report["records"]) != 6 or failures:
        raise ValueError("single-row parity failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
