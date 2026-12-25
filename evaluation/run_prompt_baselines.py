"""Compare two frozen prompt candidates on reviewed validation, never test."""

import argparse
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import threading
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from egy_ticket_serving.config import get_settings, validate_pinned_fields
from egy_ticket_serving.contracts.dataset import ScenarioRecord, Split
from egy_ticket_serving.contracts.manifest import DatasetManifest
from egy_ticket_serving.datasets.manifest import eligible_records, load_records, validate_development
from egy_ticket_serving.evaluation.metrics import Prediction, quality_metrics
from egy_ticket_serving.prompts import build_prompt_messages, system_for_task
from evaluation.smoke import parse_routing, parse_urgency, preflight_smoke


TASKS = ("routing", "urgency")


class PromptCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Literal["zero_shot", "few_shot"]
    demonstrations: bool


class PromptConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Literal["1.0.0", "2.0.0"]
    model_id: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    dtype: Literal["float32"]
    device: Literal["cpu"]
    do_sample: Literal[False]
    eos_token_id: list[int]
    seed: int
    max_input_characters: int
    max_prompt_tokens: int
    max_new_tokens: int
    attn_implementation: Literal["eager"]
    torch_num_threads: int = Field(gt=0)
    routing_system_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    urgency_system_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    demonstration_ids: list[str]
    candidates: list[PromptCandidate]

    @model_validator(mode="after")
    def matches_config_module(self):
        settings = get_settings()
        validate_pinned_fields(self, {
            "model_id": settings.model.model_id,
            "eos_token_id": list(settings.model.eos_token_ids),
            "seed": settings.evaluation.seed,
            "max_input_characters": settings.evaluation.max_input_characters,
            "max_prompt_tokens": settings.evaluation.max_prompt_tokens,
            "max_new_tokens": settings.evaluation.prompt_baseline_max_new_tokens,
        })
        return self


def load_prompt_config(path: Path) -> PromptConfig:
    config = PromptConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    if len(config.candidates) != 2 or {candidate.name for candidate in config.candidates} != {"zero_shot", "few_shot"}:
        raise ValueError("exactly zero-shot and few-shot candidates are permitted")
    return config


def validate_prompt_identity(config: PromptConfig) -> None:
    for task in TASKS:
        expected = getattr(config, f"{task}_system_sha256")
        if sha256(system_for_task(task, config.version).encode("utf-8")).hexdigest() != expected:
            raise ValueError(f"{task}_system_sha256 does not match the frozen {config.version} system prompt")


def select_demonstrations(
    records: Sequence[ScenarioRecord], scenario_ids: Sequence[str]
) -> list[ScenarioRecord]:
    if len(scenario_ids) != 4 or len(set(scenario_ids)) != 4:
        raise ValueError("few-shot requires exactly four distinct demonstration IDs")
    by_id = {record.scenario_id: record for record in records}
    selected = []
    for scenario_id in scenario_ids:
        if scenario_id not in by_id:
            raise ValueError(f"unknown demonstration ID: {scenario_id}")
        record = by_id[scenario_id]
        if record.split is not Split.TRAIN:
            raise ValueError("demonstrations must come from train")
        if record.reviewer_status != "reviewed":
            raise ValueError("demonstrations must be reviewed")
        selected.append(record)
    return selected


def _prediction(record: ScenarioRecord, task: str, parsed: dict | None) -> Prediction:
    task_label = parsed[task if task == "urgency" else "route"] if parsed else None
    return Prediction(
        scenario_id=record.scenario_id, surface_id=record.surface_id, script=record.script,
        task=task, predicted_label=task_label,
        gold_label=record.routing.value if task == "routing" else record.urgency.value,
        needs_review=record.needs_review,
        predicted_needs_review=parsed["needs_review"] if parsed else False,
        review_reason=record.review_reason.value,
        predicted_review_reason=parsed["review_reason"] if parsed else None,
        valid=parsed is not None,
    )


def _generate(model, tokenizer, messages: list[dict[str, str]], config: PromptConfig, constrained: bool = False, task: str = "routing") -> tuple[str, int]:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False, truncation=False)
    if inputs["input_ids"].shape[1] > config.max_prompt_tokens:
        raise ValueError("prompt exceeds frozen max_prompt_tokens")
    processors = None
    if constrained:
        from egy_ticket_serving.engine.constraints import CanonicalOutputTrie, PrefixConstraintProcessor
        processors = [PrefixConstraintProcessor.from_attention_mask([CanonicalOutputTrie(tokenizer, task)], inputs["attention_mask"])]
    max_new_tokens = get_settings().constrained_max_new_tokens if constrained else config.max_new_tokens
    with torch.inference_mode():
        generated = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
            eos_token_id=config.eos_token_id, pad_token_id=get_settings().model.pad_token_id,
            logits_processor=processors,
        )
    new_ids = generated[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip(), len(new_ids)


def evaluate_candidates(
    model, load_tokenizer: Callable[[], object], validation: Sequence[ScenarioRecord],
    demonstrations: Sequence[ScenarioRecord], config: PromptConfig,
    *, constrained: bool, workers: int, write_row: Callable[[dict], None], tasks: Sequence[str] = TASKS,
) -> dict:
    """Score both prompts on every ticket. Workers share one read-only model; rows keep validation order.

    Each worker sets the configured torch thread count, which is per thread, so an answer does not
    depend on the number of workers. Latency does: it is not a benchmark when workers share the CPU.
    """
    local = threading.local()

    def prepare_worker() -> None:
        torch.set_num_threads(config.torch_num_threads)
        local.tokenizer = load_tokenizer()

    def answer(job: tuple[PromptCandidate, ScenarioRecord, str]) -> tuple[Prediction, dict]:
        candidate, record, task = job
        started = time.perf_counter()
        raw_text = ""
        parsed = None
        error = None
        new_tokens = None
        try:
            messages = build_prompt_messages(record, task, demonstrations, candidate.demonstrations, config.version)
            raw_text, new_tokens = _generate(model, local.tokenizer, messages, config, constrained, task)
            parsed = parse_routing(raw_text) if task == "routing" else parse_urgency(raw_text)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        prediction = _prediction(record, task, parsed)
        return prediction, {
            "candidate": candidate.name, **prediction.model_dump(mode="json"),
            "raw_text": raw_text, "error": error, "new_tokens": new_tokens,
            "latency_seconds": round(time.perf_counter() - started, 4),
        }

    results = {}
    with ThreadPoolExecutor(workers, initializer=prepare_worker) as pool:
        for candidate in config.candidates:
            jobs = [(candidate, record, task) for record in validation for task in tasks]
            predictions = []
            for prediction, row in pool.map(answer, jobs):
                predictions.append(prediction)
                write_row(row)
            results[candidate.name] = {
                task: quality_metrics([prediction for prediction in predictions if prediction.task == task])
                for task in tasks
            }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--constrained", action="store_true")
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/public/development-manifest-v1.json"))
    parser.add_argument("--splits", type=Path, default=Path("configs/development-splits-v1.json"))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--final-test", action="store_true",
                        help="Unlock test tickets. Only for the one final evaluation, never while tuning.")
    parser.add_argument("--workers", type=int, default=1, help="Tickets answered at once by one shared model.")
    args = parser.parse_args()
    config = load_prompt_config(args.config)
    torch.set_num_threads(config.torch_num_threads)
    root = Path("configs")
    manifest = preflight_smoke(config.model_dump(), root / "model-manifest.json")
    validate_prompt_identity(config)
    records = load_records(args.data, final_test=args.final_test)
    active_manifest = DatasetManifest.model_validate_json(args.manifest.read_text(encoding="utf-8"))
    errors = validate_development(records, active_manifest, args.data, args.splits, root / "sources-v1.yaml")
    if errors:
        raise ValueError("invalid development manifest: " + "; ".join(errors))
    train = eligible_records(records, Split.TRAIN)
    validation = eligible_records(records, Split.VALIDATION)
    if len(train) + len(validation) != len(records):
        raise ValueError(f"prompt evaluation requires all {len(records)} reviewed development records")
    demonstrations = select_demonstrations(records, config.demonstration_ids)

    def load_tokenizer():
        return AutoTokenizer.from_pretrained(config.model_id, revision=config.revision, trust_remote_code=False)

    if not getattr(load_tokenizer(), "chat_template", None):
        raise ValueError("pinned tokenizer has no chat template")
    model = AutoModelForCausalLM.from_pretrained(
        config.model_id, revision=config.revision, dtype=torch.float32, trust_remote_code=False,
        attn_implementation=config.attn_implementation,
    ).to("cpu").eval()
    identity = {
        "model_revision": config.revision, "prompt_config_sha256": sha256(args.config.read_bytes()).hexdigest(),
        "constrained_decoding": args.constrained, "parser_version": "review-reason-v2",
    }
    with args.predictions.open("w", encoding="utf-8", newline="\n") as predictions_output:
        def write_row(row: dict) -> None:
            predictions_output.write(json.dumps(row | identity, ensure_ascii=False) + "\n")
            predictions_output.flush()

        results = evaluate_candidates(
            model, load_tokenizer, validation, demonstrations, config,
            constrained=args.constrained, workers=args.workers, write_row=write_row, tasks=args.tasks,
        )
    report = {
        "kind": "validation_not_frozen_test",
        "constrained_decoding": args.constrained,
        "workers": args.workers,
        "prompt_version": config.version, "tasks": args.tasks,
        "reviewer_count": active_manifest.reviewer_count,
        "reviewed_train": len(train), "reviewed_validation": len(validation),
        "data_sha256": sha256(args.data.read_bytes()).hexdigest(),
        "manifest_sha256": sha256(args.manifest.read_bytes()).hexdigest(),
        "prompt_config_sha256": sha256(args.config.read_bytes()).hexdigest(),
        "model_manifest_sha256": sha256((root / "model-manifest.json").read_bytes()).hexdigest(),
        "routing_system_sha256": config.routing_system_sha256,
        "urgency_system_sha256": config.urgency_system_sha256,
        "candidates": results,
        "note": "One fixed validation comparison; no frozen-test claims or iterative prompt selection.",
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"candidates={len(results)} reviewed_validation={len(validation)} model={manifest['revision']}")
    print(f"report written: {args.output}")


if __name__ == "__main__":
    main()
