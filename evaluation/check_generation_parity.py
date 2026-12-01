"""Compare full-context and cached decoding with pinned Transformers generate."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time
from typing import Literal

from huggingface_hub import snapshot_download
import psutil
from pydantic import BaseModel, ConfigDict, Field, model_validator
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from egy_ticket_serving.config import get_settings, validate_pinned_fields
from egy_ticket_serving.engine.cached import decode_cached
from egy_ticket_serving.engine.generation import DecodeConfig, decode_full_context
from evaluation.run_prompt_baselines import load_prompt_config, validate_prompt_identity
from evaluation.smoke import (
    ROUTING_SYSTEM,
    URGENCY_SYSTEM,
    SmokeCase,
    preflight_smoke,
    render_prompt,
)


class ParityCase(SmokeCase):
    left_pad_tokens: int = Field(default=0, ge=0, le=8)


class GenerationParityConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    dtype: Literal["float32"]
    device: Literal["cpu"]
    do_sample: Literal[False]
    eos_token_id: list[int]
    seed: int
    max_input_characters: int
    max_prompt_tokens: int
    max_new_tokens: int = Field(ge=1)
    attn_implementation: Literal["eager"]
    pad_left: Literal[True]
    include_eos_case: Literal[True]
    logits_atol: float = Field(gt=0)
    logits_rtol: float = Field(ge=0)
    cases: list[ParityCase] = Field(min_length=1, max_length=8)

    def expected_max_prompt_tokens(self) -> int:
        return get_settings().evaluation.max_prompt_tokens

    @model_validator(mode="after")
    def matches_config_module(self):
        settings = get_settings()
        validate_pinned_fields(self, {
            "model_id": settings.model.model_id,
            "eos_token_id": list(settings.model.eos_token_ids),
            "seed": settings.evaluation.seed,
            "max_input_characters": settings.evaluation.max_input_characters,
            "max_prompt_tokens": self.expected_max_prompt_tokens(),
        })
        limit = settings.evaluation.generation_parity_max_new_tokens
        if self.max_new_tokens > limit:
            raise ValueError(f"max_new_tokens must be <= {limit}")
        return self


def _trace_timing(trace) -> dict:
    return {
        "prefill_seconds": trace.prefill_seconds,
        "ttft_seconds": trace.ttft_seconds,
        "inter_token_seconds": [step.elapsed_seconds for step in trace.steps[1:]],
        "total_decode_seconds": trace.total_decode_seconds,
    }


def compare_forward_logits(full_shapes, cached_shapes, tolerance):
    differences = [
        float((first["_logits"] - second["_logits"]).abs().max())
        for first, second in zip(full_shapes, cached_shapes, strict=True)
    ]
    return {
        "max_logit_difference": max(differences, default=None),
        "compared_logit_steps": len(differences),
        "logits_within_tolerance": bool(differences) and all(
            torch.allclose(
                first["_logits"], second["_logits"],
                atol=tolerance["atol"], rtol=tolerance["rtol"],
            )
            for first, second in zip(full_shapes, cached_shapes, strict=True)
        ),
    }


def _generate_greedily(model, input_ids, attention_mask, config):
    with torch.inference_mode():
        return model.generate(
            input_ids=input_ids, attention_mask=attention_mask,
            max_new_tokens=config.max_new_tokens, do_sample=False,
            temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
            eos_token_id=list(config.eos_token_ids), pad_token_id=config.pad_token_id,
        )


def normalize_generated_ids(generated_ids, eos_token_ids, pad_token_id):
    first_eos = next((index for index, token in enumerate(generated_ids) if token in eos_token_ids), None)
    if first_eos is None:
        return list(generated_ids), "max_new_tokens"
    if any(token != pad_token_id for token in generated_ids[first_eos + 1:]):
        raise ValueError("generate returned non-padding content after EOS")
    return list(generated_ids[:first_eos]), "eos"


def validate_parity_records(records):
    failures = [
        record.get("id", "<unknown>") for record in records
        if record["model_error"] is not None
        or record["sequence_parity"] is not True
        or record["logits_within_tolerance"] is not True
        or (record.get("left_pad_tokens", 0) > 0 and record.get("padded_isolated_parity") is not True)
        or (record["id"] == "parity_eos_probe" and record["generate_stop_reason"] != "eos")
        or (record["id"] == "parity_billing_left_pad" and record.get("left_pad_tokens", 0) < 1)
    ]
    if failures:
        raise ValueError("parity gate failed: " + ", ".join(failures))
    required = {"parity_eos_probe", "parity_billing_left_pad"}
    missing = required - {record["id"] for record in records}
    if missing:
        raise ValueError("parity gate failed: missing " + ", ".join(sorted(missing)))


def validate_one_case_parity(record):
    failures = (
        record["model_error"] is not None,
        record["sequence_parity"] is not True,
        record["logits_within_tolerance"] is not True,
        record.get("left_pad_tokens", 0) > 0 and record.get("padded_isolated_parity") is not True,
    )
    if any(failures):
        raise ValueError("one-case parity gate failed: " + record.get("id", "<unknown>"))


def compare_generation_paths(
    model, input_ids: torch.Tensor, attention_mask: torch.Tensor, config: DecodeConfig
) -> dict:
    from evaluation.cache_mechanics import public_forward_shapes, trace_model_calls

    comparison = {
        "full_context_tokens": [], "cached_tokens": [], "generate_tokens": [],
        "generate_stop_reason": None, "model_error": None,
        "sequence_parity": None, "logits_within_tolerance": None,
        "full_context_forward_count": None, "cached_forward_count": None,
        "logit_tolerance": {"atol": config.logits_atol, "rtol": config.logits_rtol},
        "rss_bytes_before": psutil.Process().memory_info().rss,
    }
    try:
        with trace_model_calls(model) as full_shapes:
            full = decode_full_context(model, input_ids, attention_mask, config)
        cached_started = time.perf_counter()
        with trace_model_calls(model) as cached_shapes:
            cached = decode_cached(model, input_ids, attention_mask, config, collect_logits=True)
        cached_seconds = time.perf_counter() - cached_started
        generate_started = time.perf_counter()
        with trace_model_calls(model) as generate_shapes:
            generated = _generate_greedily(model, input_ids, attention_mask, config)
        generate_seconds = time.perf_counter() - generate_started
        generated_ids = generated[0][input_ids.shape[1]:].tolist()
        visible_ids, generate_stop_reason = normalize_generated_ids(
            generated_ids, config.eos_token_ids, config.pad_token_id,
        )
        tolerance = comparison["logit_tolerance"]
        comparison.update(compare_forward_logits(full_shapes, cached_shapes, tolerance))
        difference = comparison["max_logit_difference"]
        comparison.update({
            "full_context_tokens": full.token_ids,
            "cached_tokens": cached.token_ids,
            "generate_tokens": visible_ids,
            "generate_stop_reason": generate_stop_reason,
            "full_context_forward_count": full.forward_count,
            "cached_forward_count": cached.forward_count,
            "full_context_timing": _trace_timing(full),
            "cached_timing": _trace_timing(cached),
            "generate_timing": {"total_decode_seconds": generate_seconds},
            "cached_total_seconds": cached_seconds,
            "full_context_cached_max_logit_difference": difference,
            "forward_shapes": {
                "full_context": public_forward_shapes(full_shapes),
                "cached": public_forward_shapes(cached_shapes),
                "generate": public_forward_shapes(generate_shapes),
            },
            "sequence_parity": (
                full.token_ids == cached.token_ids == visible_ids
                and full.stop_reason == cached.stop_reason == generate_stop_reason
            ),
        })
    except Exception as exc:
        comparison["model_error"] = f"{type(exc).__name__}: {exc}"
    comparison["rss_bytes_after"] = psutil.Process().memory_info().rss
    return comparison


def verify_pinned_files(manifest: dict, config: GenerationParityConfig) -> dict[str, str]:
    snapshot_path = snapshot_download(
        config.model_id, revision=config.revision, local_files_only=True,
        allow_patterns=list(manifest["file_sha256"]),
    )
    pinned_paths = {
        filename: Path(snapshot_path) / filename for filename in manifest["file_sha256"]
    }
    validate_pinned_files(manifest, pinned_paths)
    return {
        filename: sha256(path.read_bytes()).hexdigest()
        for filename, path in sorted(pinned_paths.items())
    }


def validate_pinned_files(manifest: dict, pinned_paths: dict[str, Path]) -> None:
    for filename, path in pinned_paths.items():
        actual_hash = sha256(path.read_bytes()).hexdigest()
        if actual_hash != manifest["file_sha256"][filename]:
            raise ValueError(f"{filename} does not match pinned model manifest")


def validate_environment(environment: dict) -> None:
    if environment["python"] != platform.python_version():
        raise ValueError("python does not match the environment snapshot")
    for package, pinned_version in environment["packages"].items():
        if version(package) != pinned_version:
            raise ValueError(f"{package} does not match the environment snapshot")
    if environment["device"] != "cpu" or environment["dtype"] != "float32":
        raise ValueError("environment must describe CPU FP32")
    if environment.get("torch_num_threads") is not None:
        import torch
        if environment["torch_num_threads"] != torch.get_num_threads():
            raise ValueError("torch_num_threads does not match the environment snapshot")
        if environment["attn_implementation"] != "eager":
            raise ValueError("environment must pin eager attention")


def build_generation_report(
    config: GenerationParityConfig, config_path: Path, manifest_path: Path, root: Path,
) -> dict:
    manifest = preflight_smoke(config.model_dump(), manifest_path)
    prompt_config = load_prompt_config(root / "configs" / "prompts-v1.yaml")
    torch.set_num_threads(prompt_config.torch_num_threads)
    validate_prompt_identity(prompt_config)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_id, revision=config.revision, trust_remote_code=False,
        local_files_only=True,
    )
    if not tokenizer.chat_template:
        raise ValueError("pinned tokenizer has no chat template")
    environment_path = root / "artifacts" / "public" / "environment-v1.json"
    environment = json.loads(environment_path.read_text(encoding="utf-8"))
    validate_environment(environment)
    return {
        "kind": "development_generation_parity_not_benchmark",
        "model_id": config.model_id, "model_revision": config.revision,
        "trust_remote_code": False,
        "model_manifest_sha256": sha256(manifest_path.read_bytes()).hexdigest(),
        "config_sha256": sha256(config_path.read_bytes()).hexdigest(),
        "prompt_config_sha256": sha256((root / "configs" / "prompts-v1.yaml").read_bytes()).hexdigest(),
        "environment_sha256": sha256(environment_path.read_bytes()).hexdigest(),
        "environment": environment,
        "routing_system_sha256": sha256(ROUTING_SYSTEM.encode("utf-8")).hexdigest(),
        "urgency_system_sha256": sha256(URGENCY_SYSTEM.encode("utf-8")).hexdigest(),
        "chat_template_sha256": sha256(tokenizer.chat_template.encode("utf-8")).hexdigest(),
        "file_sha256": verify_pinned_files(manifest, config),
        "packages": {
            package: version(package)
            for package in ("torch", "transformers", "huggingface_hub", "safetensors", "psutil")
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": config.device, "dtype": config.dtype,
        "attn_implementation": config.attn_implementation,
        "torch_num_threads": torch.get_num_threads(),
        "seed": config.seed,
        "decode_config": DecodeConfig(
            max_new_tokens=config.max_new_tokens,
            logits_atol=config.logits_atol, logits_rtol=config.logits_rtol,
        ).model_dump(mode="json") | {"do_sample": config.do_sample},
        "timing_unit": "wall_seconds",
        "timing_note": "Independent in-process paths, sequential runs without warmup; not a speedup benchmark.",
        "records": [],
    }


def tokenize_case(tokenizer, case, decode_config, max_prompt_tokens):
    prompt = render_prompt(tokenizer, case.task, case.text)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False, truncation=False)
    if case.left_pad_tokens:
        pads = torch.full((1, case.left_pad_tokens), decode_config.pad_token_id, dtype=inputs["input_ids"].dtype)
        inputs["input_ids"] = torch.cat([pads, inputs["input_ids"]], dim=1)
        inputs["attention_mask"] = torch.cat([torch.zeros_like(pads), inputs["attention_mask"]], dim=1)
    if inputs["input_ids"].shape[1] > max_prompt_tokens:
        raise ValueError("parity prompt exceeds configured token limit")
    return prompt, inputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prompt_settings = load_prompt_config(args.config.parent / "prompts-v1.yaml")
    torch.set_num_threads(prompt_settings.torch_num_threads)
    config = GenerationParityConfig.model_validate(
        yaml.safe_load(args.config.read_text(encoding="utf-8"))
    )
    root = args.config.parent.parent
    manifest_path = args.config.parent / "model-manifest.json"
    report = build_generation_report(config, args.config, manifest_path, root)
    load_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_id, revision=config.revision, trust_remote_code=False,
        local_files_only=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        config.model_id, revision=config.revision, dtype=torch.float32,
        trust_remote_code=False, attn_implementation=config.attn_implementation,
        local_files_only=True,
    ).to(config.device).eval()
    report["cold_load_seconds"] = time.perf_counter() - load_started
    report["rss_bytes_after_load"] = psutil.Process().memory_info().rss
    decode_config = DecodeConfig(
        max_new_tokens=config.max_new_tokens,
        logits_atol=config.logits_atol, logits_rtol=config.logits_rtol,
    )
    for case in config.cases:
        torch.manual_seed(config.seed)
        prompt, inputs = tokenize_case(tokenizer, case, decode_config, config.max_prompt_tokens)
        comparison = compare_generation_paths(
            model, inputs["input_ids"], inputs["attention_mask"], decode_config,
        )
        comparison.update({
            "id": case.id, "task": case.task, "left_pad_tokens": case.left_pad_tokens,
            "prompt_tokens": inputs["input_ids"].shape[1],
            "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest(),
        })
        if case.left_pad_tokens:
            _, isolated_inputs = tokenize_case(
                tokenizer, case.model_copy(update={"left_pad_tokens": 0}), decode_config, config.max_prompt_tokens,
            )
            isolated = compare_generation_paths(
                model, isolated_inputs["input_ids"], isolated_inputs["attention_mask"], decode_config,
            )
            comparison["isolated_comparison"] = {
                "tokens": isolated["full_context_tokens"],
                "stop_reason": isolated["generate_stop_reason"],
                "model_error": isolated["model_error"],
            }
            comparison["padded_isolated_parity"] = (
                comparison["full_context_tokens"] == isolated["full_context_tokens"]
                and comparison["generate_stop_reason"] == isolated["generate_stop_reason"]
            )
        report["records"].append(comparison)
        print(f"{case.id}: parity={comparison['sequence_parity']} error={comparison['model_error']}", flush=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    parity = sum(record["sequence_parity"] is True for record in report["records"])
    print(f"cases={len(report['records'])} parity={parity}")
    print(f"report written: {args.output}")
    validate_parity_records(report["records"])

if __name__ == "__main__":
    main()
