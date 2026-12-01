"""Local KV-cache tensor-shape, mutation, and matched-timing experiments."""

import argparse
from hashlib import sha256
import json
from statistics import median
from contextlib import contextmanager
from pathlib import Path
import time
from typing import Literal

import torch
import yaml

from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluation.check_generation_parity import (
    GenerationParityConfig,
    build_generation_report,
    compare_generation_paths,
    tokenize_case,
    validate_parity_records,
)
from egy_ticket_serving.engine.cached import decode_cached
from egy_ticket_serving.engine.generation import DecodeConfig, decode_full_context


class CacheExperimentConfig(GenerationParityConfig):
    trust_remote_code: Literal[False]
    repetitions: Literal[5]
    warmups_per_path: Literal[1]
    lengths: Literal[[20, 200]]
    mutation: Literal["physical_mask_length"]

    def parity_case(self):
        selected = [case for case in self.cases if case.id == "parity_billing"]
        if len(selected) != 1:
            raise ValueError("one parity_billing case is required")
        return selected[0]


def load_experiment_config(path: Path) -> CacheExperimentConfig:
    return CacheExperimentConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


@contextmanager
def trace_model_calls(model):
    """Observe actual model invocations; forward count alone cannot show tensor work."""
    forward_shapes = []
    attribute_name = "forward" if hasattr(model, "forward") else "__call__"
    original_forward = getattr(model, attribute_name)

    def traced_forward(*args, **kwargs):
        started = time.perf_counter()
        try:
            return original_forward(*args, **kwargs)
        finally:
            input_ids = kwargs["input_ids"]
            attention_mask = kwargs["attention_mask"]
            forward_shapes.append({
                "call_index": len(forward_shapes),
                "input_shape": list(input_ids.shape),
                "mask_shape": list(attention_mask.shape),
                "position_ids": kwargs.get("position_ids").tolist() if kwargs.get("position_ids") is not None else None,
                "use_cache": kwargs["use_cache"],
                "elapsed_seconds": time.perf_counter() - started,
            })

    setattr(model, attribute_name, traced_forward)
    try:
        yield forward_shapes
    finally:
        setattr(model, attribute_name, original_forward)


def make_length_fixture(length: int) -> tuple[torch.Tensor, torch.Tensor]:
    if length not in (20, 200):
        raise ValueError("timing fixtures are fixed at 20 or 200 tokens")
    input_ids = torch.arange(length, dtype=torch.long).remainder(100).unsqueeze(0)
    return input_ids, torch.ones_like(input_ids)


def physical_position_next_token(model, state, token_id: int) -> torch.Tensor:
    """Deliberately use physical mask length; this is not the production rule."""
    next_input = torch.tensor([[token_id]], dtype=state.attention_mask.dtype)
    state.attention_mask = torch.cat([
        state.attention_mask,
        torch.ones((state.attention_mask.shape[0], 1), dtype=state.attention_mask.dtype),
    ], dim=1)
    state.next_position = torch.full(
        (state.attention_mask.shape[0],), state.attention_mask.shape[1] - 1,
        dtype=state.next_position.dtype,
    )
    outputs = model(
        input_ids=next_input, attention_mask=state.attention_mask,
        position_ids=state.next_position.unsqueeze(-1), cache=state.cache,
        use_cache=True, logits_to_keep=1,
    )
    state.cache = outputs.cache
    return outputs.logits[:, -1]


def compare_padded_mutation(model) -> dict:
    config = DecodeConfig(max_new_tokens=3, pad_token_id=3)
    padded_ids = torch.tensor([[3, 3, 11, 12]])
    padded_mask = torch.tensor([[0, 0, 1, 1]])
    isolated_ids = torch.tensor([[11, 12]])
    isolated_mask = torch.ones_like(isolated_ids)
    import egy_ticket_serving.engine.cached as cached_module

    original_next_token = cached_module._next_token
    cached_module._next_token = physical_position_next_token
    try:
        with trace_model_calls(model) as forward_shapes:
            padded = decode_cached(model, padded_ids, padded_mask, config)
        with trace_model_calls(model) as isolated_shapes:
            isolated = decode_cached(model, isolated_ids, isolated_mask, config)
    finally:
        cached_module._next_token = original_next_token
    padded_positions = [call["position_ids"] for call in forward_shapes[1:]]
    correct_positions = [[index + 2] for index in range(padded.forward_count - 1)]
    return {
        "kind": "intentional_failed_cache_position_mutation",
        "mutation": "physical_mask_length",
        "padded": {
            "token_ids": padded.token_ids, "stop_reason": padded.stop_reason,
            "forward_count": padded.forward_count, "forward_shapes": forward_shapes,
        },
        "isolated": {
            "token_ids": isolated.token_ids, "stop_reason": isolated.stop_reason,
            "forward_count": isolated.forward_count, "forward_shapes": isolated_shapes,
        },
        "padded_isolated_parity": (
            padded.token_ids == isolated.token_ids and padded.stop_reason == isolated.stop_reason
        ),
        "position_invariant_holds": padded_positions == correct_positions,
        "expected_correct_position_ids": correct_positions,
    }


def summarize_timing(pairs: list[dict]) -> dict:
    full_seconds = []
    cached_seconds = []
    for pair in pairs:
        full = pair["full_context"]
        cached = pair["cached"]
        if full["token_ids"] != cached["token_ids"] or full["stop_reason"] != cached["stop_reason"]:
            raise ValueError("timing outputs differ")
        if not pair["logits_within_tolerance"]:
            raise ValueError("timing logits differ")
        full_seconds.append(full["wall_seconds"])
        cached_seconds.append(cached["wall_seconds"])
    ratios = [full / cached for full, cached in zip(full_seconds, cached_seconds, strict=True)]
    return {
        "median_full_seconds": median(full_seconds),
        "median_cached_seconds": median(cached_seconds),
        "median_speedup": median(ratios),
        "min_speedup": min(ratios),
        "max_speedup": max(ratios),
        "ratios": ratios,
        "pairs": len(pairs),
    }


def timing_config(lengths=(20, 200)) -> CacheExperimentConfig:
    config = load_experiment_config(Path("configs/cache-mechanics-v1.yaml"))
    return config.model_copy(update={"lengths": list(lengths)})


def measure_length(model, decoders, decode_config, config, length) -> list[dict]:
    input_ids, attention_mask = make_length_fixture(length)
    for decoder in decoders.values():
        for _ in range(config.warmups_per_path):
            decoder(model, input_ids, attention_mask, decode_config)
    pairs = []
    for repetition in range(config.repetitions):
        order = ["full_context", "cached"] if repetition % 2 == 0 else ["cached", "full_context"]
        pair = {"length": length, "repetition": repetition, "order": order}
        for path_name in order:
            pair[path_name] = measure_decoder(
                model, decoders[path_name], decode_config, input_ids, attention_mask,
            )
        compare_pair_logits(pair, decode_config)
        summarize_timing([pair])
        pairs.append(pair)
    return pairs


def measure_decoder(model, decoder, decode_config, input_ids, attention_mask) -> dict:
    started = time.perf_counter()
    with trace_model_calls(model) as forward_shapes:
        trace = decoder(model, input_ids, attention_mask, decode_config)
    return {
        "wall_seconds": time.perf_counter() - started,
        "trace_total_seconds": trace.total_decode_seconds,
        "prefill_seconds": trace.prefill_seconds,
        "ttft_seconds": trace.ttft_seconds,
        "forward_count": trace.forward_count,
        "forward_shapes": forward_shapes,
        "token_ids": trace.token_ids,
        "generated_tokens": len(trace.token_ids),
        "stop_reason": trace.stop_reason,
        "_logits": [step.logits for step in trace.steps],
    }


def compare_pair_logits(pair: dict, decode_config: DecodeConfig) -> None:
    full_logits = pair["full_context"].pop("_logits")
    cached_logits = pair["cached"].pop("_logits")
    pair["max_logit_difference"] = max(
        (float((first - second).abs().max()) for first, second in zip(
            full_logits, cached_logits, strict=True,
        )), default=0.0,
    )
    pair["logits_within_tolerance"] = all(
        torch.allclose(
            first, second, atol=decode_config.logits_atol, rtol=decode_config.logits_rtol,
        )
        for first, second in zip(full_logits, cached_logits, strict=True)
    )


def measure_timing(model, config: CacheExperimentConfig) -> dict:
    decoders = {"full_context": decode_full_context, "cached": decode_cached}
    decode_config = DecodeConfig(
        max_new_tokens=config.max_new_tokens,
        logits_atol=config.logits_atol, logits_rtol=config.logits_rtol,
    )
    pairs = []
    for length in config.lengths:
        pairs.extend(measure_length(model, decoders, decode_config, config, length))
    return {
        "kind": "local_cache_timing_not_benchmark",
        "lengths": config.lengths,
        "repetitions": config.repetitions,
        "warmups_per_path": config.warmups_per_path,
        "max_new_tokens": config.max_new_tokens,
        "pairs": pairs,
        "summary": summarize_timing(pairs),
        "by_length": {
            str(length): summarize_timing([
                pair for pair in pairs if pair["length"] == length
            ]) for length in config.lengths
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("parity", "mutation", "timing"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = load_experiment_config(args.config)
    root = args.config.parent.parent
    report = build_generation_report(config, args.config, root / "configs" / "model-manifest.json", root)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_id, revision=config.revision, trust_remote_code=False,
        local_files_only=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        config.model_id, revision=config.revision, dtype=torch.float32,
        trust_remote_code=False, attn_implementation=config.attn_implementation,
        local_files_only=True,
    ).to(config.device).eval()
    decode_config = DecodeConfig(
        max_new_tokens=config.max_new_tokens,
        logits_atol=config.logits_atol, logits_rtol=config.logits_rtol,
    )
    if args.command == "parity":
        prompt, inputs = tokenize_case(
            tokenizer, config.parity_case(), decode_config, config.max_prompt_tokens,
        )
        comparison = compare_generation_paths(
            model, inputs["input_ids"], inputs["attention_mask"], decode_config,
        )
        report["records"] = [comparison | {
            "id": config.parity_case().id,
            "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest(),
        }]
    elif args.command == "mutation":
        report = compare_padded_mutation(model)
    else:
        report = measure_timing(model, config)
        report["logit_tolerance"] = {
            "atol": config.logits_atol, "rtol": config.logits_rtol,
        }
        report["fixture"] = {
            "kind": "synthetic_token_length_fixture_not_chat_prompt",
            "batch_size": 1,
            "token_ids": "torch.arange(length).remainder(100)",
            "attention_mask": "all ones; physical length equals valid-token count",
            "dtype": config.dtype, "device": config.device,
            "attn_implementation": config.attn_implementation,
        }
        report["logit_tolerance"] = {
            "atol": config.logits_atol, "rtol": config.logits_rtol,
        }
        report["logit_tolerance"] = {
            "atol": config.logits_atol, "rtol": config.logits_rtol,
        }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"report written: {args.output}")
    if args.command == "parity":
        validate_parity_records(report["records"])
    if args.command == "mutation" and report["position_invariant_holds"]:
        raise RuntimeError("intentional position mutation did not violate the position invariant")


if __name__ == "__main__":
    main()
