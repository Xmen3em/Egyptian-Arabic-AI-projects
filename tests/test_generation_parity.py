from pathlib import Path

from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config

from types import SimpleNamespace
import time

import pytest
import torch

from egy_ticket_serving.engine.cached import decode_cached
from egy_ticket_serving.engine.generation import DecodeConfig, decode_full_context
from evaluation.check_generation_parity import (
    GenerationParityConfig,
    build_generation_report,
    compare_generation_paths,
    normalize_generated_ids,
    validate_environment,
    validate_one_case_parity,
    validate_parity_records,
    validate_pinned_files,
)

class ParityStub:
    config = Qwen2Config(
        hidden_size=8, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=1, num_key_value_heads=1, vocab_size=151700,
    )

    def __init__(self):
        self.generate_kwargs = []

    def forward(self, input_ids, attention_mask, use_cache, logits_to_keep, position_ids=None, cache=None):
        if cache is None:
            cache = DynamicCache(config=self.config)
        length = input_ids.shape[1]
        cache.update(torch.zeros((1, 1, length, 8)), torch.zeros((1, 1, length, 8)), 0)
        logits = torch.full((1, 1, 151700), -1000.0)
        logits[0, 0, 20 if length == 2 else 151645] = 1000.0
        return SimpleNamespace(logits=logits, cache=cache)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def generate(self, **kwargs):
        self.generate_kwargs.append(kwargs)
        return torch.tensor([[11, 12, 20, 151645]])


def test_parity_runner_forwards_exact_greedy_settings_and_counts():
    model = ParityStub()
    result = compare_generation_paths(
        model, torch.tensor([[11, 12]]), torch.tensor([[1, 1]]),
        DecodeConfig(max_new_tokens=2, logits_atol=0.0001, logits_rtol=0.0001),
    )
    assert result["generate_tokens"] == [20]
    assert result["generate_stop_reason"] == "eos"
    kwargs = model.generate_kwargs[0]
    assert kwargs["do_sample"] is False
    assert kwargs["temperature"] is None
    assert kwargs["top_p"] is None
    assert kwargs["top_k"] is None
    assert kwargs["repetition_penalty"] == 1.0
    assert kwargs["eos_token_id"] == [151645, 151643]
    assert kwargs["pad_token_id"] == 151643
    assert kwargs["max_new_tokens"] == 2
    assert result["full_context_tokens"] == result["cached_tokens"]
    assert result["logit_tolerance"]["atol"] == 0.0001
    assert "prefill_seconds" in result["cached_timing"]
    assert "ttft_seconds" in result["cached_timing"]
    assert "inter_token_seconds" in result["cached_timing"]
    assert result["model_error"] is None
    assert result["sequence_parity"] is True
    assert result["logits_within_tolerance"] is True
    assert result["cached_total_seconds"] >= result["cached_timing"]["total_decode_seconds"]
    assert result["generate_timing"]["total_decode_seconds"] >= 0
    assert result["rss_bytes_before"] >= 0


def test_failed_comparison_preserves_error_and_null_counts():
    class FailedModel(ParityStub):
        def forward(self, **kwargs):
            raise RuntimeError("controlled model failure")

        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)

    comparison = compare_generation_paths(
        FailedModel(), torch.tensor([[11, 12]]), torch.tensor([[1, 1]]),
        DecodeConfig(max_new_tokens=2),
    )
    assert comparison["model_error"] == "RuntimeError: controlled model failure"
    assert comparison["sequence_parity"] is None
    assert comparison["full_context_forward_count"] is None
    assert comparison["cached_forward_count"] is None


def test_generation_time_is_not_included_in_cached_total():
    class TimingStub(ParityStub):
        def generate(self, **kwargs):
            self.generate_kwargs.append(kwargs)
            start = time.perf_counter()
            while time.perf_counter() - start < 0.03:
                pass
            return torch.tensor([[11, 12, 20, 151645]])

    comparison = compare_generation_paths(
        TimingStub(), torch.tensor([[11, 12]]), torch.tensor([[1, 1]]),
        DecodeConfig(max_new_tokens=2),
    )
    assert comparison["model_error"] is None
    assert comparison["cached_total_seconds"] < comparison["generate_timing"]["total_decode_seconds"]


def _snapshot_mismatch() -> str | None:
    """Why this machine cannot reproduce environment-v1.json, or None when it can."""
    import json
    import platform
    from importlib.metadata import PackageNotFoundError, version
    from huggingface_hub import try_to_load_from_cache

    snapshot = json.loads(Path("artifacts/public/environment-v1.json").read_text(encoding="utf-8"))
    if platform.python_version() != snapshot["python"]:
        return f"python {platform.python_version()} != {snapshot['python']}"
    for package, pinned in snapshot["packages"].items():
        try:
            installed = version(package)
        except PackageNotFoundError:
            installed = "missing"
        if installed != pinned:
            return f"{package} {installed} != {pinned}"
    cached = try_to_load_from_cache(
        "Qwen/Qwen2.5-0.5B-Instruct", "tokenizer.json",
        revision="7ae557604adf67be50417f59c2c2f167def9a775",
    )
    if not isinstance(cached, str):
        return "pinned Qwen/Qwen2.5-0.5B-Instruct@7ae5576 is not in the local Hugging Face cache"
    return None


_MISMATCH = _snapshot_mismatch()


# The report refuses to build unless the running interpreter and packages match
# artifacts/public/environment-v1.json exactly (Python 3.12.6, torch 2.15.0,
# transformers 5.24.1, huggingface_hub 2.5.0, safetensors 0.8.0, accelerate 1.16.0,
# Windows 11 CPU FP32) and the pinned model is cached. That strictness is the point of
# the evidence, so the test is skipped elsewhere instead of loosened.
@pytest.mark.skipif(
    _MISMATCH is not None,
    reason=f"needs the environment-v1.json snapshot (Python 3.12.6 + pinned packages + cached model): {_MISMATCH}",
)
def test_report_binds_config_prompts_environment_and_actual_tokenizer():
    config = GenerationParityConfig.model_validate({
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
        "dtype": "float32", "device": "cpu", "do_sample": False,
        "eos_token_id": [151645, 151643], "seed": 42,
        "max_input_characters": 500, "max_prompt_tokens": 768,
        "max_new_tokens": 8, "attn_implementation": "eager",
        "pad_left": True, "include_eos_case": True,
        "logits_atol": 0.0001, "logits_rtol": 0.0001,
        "cases": [{"id": "one", "task": "routing", "text": "original synthetic ticket"}],
    })
    report = build_generation_report(
        config,
        Path("configs/generation-parity-v1.yaml"),
        Path("configs/model-manifest.json"),
        Path.cwd(),
    )
    assert report["model_manifest_sha256"]
    assert report["config_sha256"]
    assert report["prompt_config_sha256"]
    assert report["environment_sha256"]
    assert report["file_sha256"]["tokenizer.json"]
    assert report["file_sha256"]["tokenizer_config.json"]
    assert report["file_sha256"]["generation_config.json"]
    assert report["file_sha256"]["config.json"]
    assert report["routing_system_sha256"]
    assert report["urgency_system_sha256"]
    assert report["chat_template_sha256"]
    assert report["seed"] == 42
    assert report["decode_config"]["eos_token_ids"] == [151645, 151643]
    assert report["records"] == []
    assert "text" not in report


def test_pinned_file_mismatch_is_rejected(tmp_path):
    manifest = {
        "file_sha256": {"config.json": "a" * 64},
    }
    actual_path = tmp_path / "config.json"
    actual_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="config.json"):
        validate_pinned_files(manifest, {"config.json": actual_path})


def test_logit_tolerance_rejects_meaningful_difference():
    class DifferentLogitsStub(ParityStub):
        def forward(self, input_ids, attention_mask, use_cache, **kwargs):
            output = super().forward(
                input_ids=input_ids, attention_mask=attention_mask,
                use_cache=use_cache, **kwargs,
            )
            if use_cache:
                output.logits[0, 0, 100] += 0.01
            return output

        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)

    comparison = compare_generation_paths(
        DifferentLogitsStub(), torch.tensor([[11, 12]]), torch.tensor([[1, 1]]),
        DecodeConfig(max_new_tokens=2, logits_atol=0.0001, logits_rtol=0),
    )
    assert comparison["sequence_parity"] is True
    assert comparison["logits_within_tolerance"] is False
    assert comparison["full_context_cached_max_logit_difference"] == pytest.approx(0.01, abs=1e-5)


def test_eos_normalization_keeps_only_tokens_before_first_eos():
    visible, stop = normalize_generated_ids([20, 151645, 151643], (151645, 151643), 151643)
    assert visible == [20]
    assert stop == "eos"
    with pytest.raises(ValueError, match="after EOS"):
        normalize_generated_ids([20, 151645, 21], (151645, 151643), 151645)


def test_parity_gate_rejects_errors_mismatches_and_logit_violations():
    base = {"id": "ordinary_case", "model_error": None, "sequence_parity": True, "logits_within_tolerance": True}
    validate_parity_records([
        base | {"id": "parity_eos_probe", "generate_stop_reason": "eos"},
        base | {"id": "parity_billing_left_pad", "left_pad_tokens": 3, "padded_isolated_parity": True},
    ])
    for field, failure in (
        ("model_error", "RuntimeError: forward failed"),
        ("sequence_parity", False),
        ("logits_within_tolerance", False),
        ("sequence_parity", None),
    ):
        with pytest.raises(ValueError, match="parity gate failed"):
            validate_parity_records([base | {field: failure}])


def test_general_parity_gate_accepts_valid_six_case_records():
    import yaml

    config = yaml.safe_load(Path("configs/generation-parity-v1.yaml").read_text(encoding="utf-8"))
    records = []
    for case in config["cases"]:
        records.append({
            "id": case["id"], "model_error": None,
            "sequence_parity": True, "logits_within_tolerance": True,
            "generate_stop_reason": "eos" if case["id"] == "parity_eos_probe" else "max_new_tokens",
            "left_pad_tokens": case.get("left_pad_tokens", 0),
            "padded_isolated_parity": True,
        })
    validate_parity_records(records)


def test_one_case_cache_experiment_validates_correctness_without_full_suite_cases():
    record = {
        "id": "parity_billing", "model_error": None,
        "sequence_parity": True, "logits_within_tolerance": True,
        "generate_stop_reason": "max_new_tokens", "left_pad_tokens": 0,
    }
    validate_one_case_parity(record)
    with pytest.raises(ValueError, match="parity_billing"):
        validate_one_case_parity(record | {"sequence_parity": False})


def test_required_eos_and_padding_evidence_is_enforced():
    base = {"model_error": None, "sequence_parity": True, "logits_within_tolerance": True}
    records = [
        base | {"id": "parity_eos_probe", "generate_stop_reason": "eos"},
        base | {"id": "parity_billing_left_pad", "left_pad_tokens": 3, "padded_isolated_parity": True},
    ]
    validate_parity_records(records)
    with pytest.raises(ValueError, match="parity_eos_probe"):
        validate_parity_records([records[0] | {"generate_stop_reason": "max_new_tokens"}, records[1]])
    with pytest.raises(ValueError, match="parity_billing_left_pad"):
        validate_parity_records([records[0], records[1] | {"left_pad_tokens": 0}])


def test_environment_mismatch_invalidates_reproducibility_claim():
    with pytest.raises(ValueError, match="python does not match"):
        validate_environment({
            "python": "0.0.0",
            "packages": {"torch": "0.0.0"},
        })
