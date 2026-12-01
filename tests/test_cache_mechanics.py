from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM
import yaml

from egy_ticket_serving.engine.cached import decode_cached, prefill
from egy_ticket_serving.engine.generation import DecodeConfig
from evaluation.cache_mechanics import (
    load_experiment_config,
    make_length_fixture,
    measure_timing,
    timing_config,
    physical_position_next_token,
    summarize_timing,
    trace_model_calls,
)


def tiny_model():
    torch.manual_seed(42)
    return Qwen2ForCausalLM(Qwen2Config(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, vocab_size=200,
        max_position_embeddings=64,
    )).eval()


def eos_model():
    class EosModel:
        config = Qwen2Config(
            hidden_size=8, intermediate_size=16, num_hidden_layers=1,
            num_attention_heads=1, num_key_value_heads=1, vocab_size=151700,
        )

        def __call__(self, input_ids, attention_mask, position_ids, use_cache, cache=None, logits_to_keep=1):
            cache = cache or DynamicCache(config=self.config)
            cache.update(
                torch.zeros((1, 1, input_ids.shape[1], 8)),
                torch.zeros((1, 1, input_ids.shape[1], 8)), 0,
            )
            logits = torch.full((1, 1, 151700), -1000.0)
            logits[0, 0, 151645] = 1000.0
            return SimpleNamespace(logits=logits, cache=cache)

    return EosModel()


def test_traced_cached_decode_records_actual_forward_shapes():
    model = tiny_model()
    with trace_model_calls(model) as forward_shapes:
        trace = decode_cached(
            model, torch.tensor([[3, 3, 11, 12]]), torch.tensor([[0, 0, 1, 1]]),
            DecodeConfig(max_new_tokens=3, pad_token_id=3),
        )
    assert trace.forward_count == len(forward_shapes)
    assert [call["input_shape"] for call in forward_shapes] == [[1, 4], [1, 1], [1, 1]]
    assert [call["mask_shape"] for call in forward_shapes] == [[1, 4], [1, 5], [1, 6]]
    assert [call["position_ids"] for call in forward_shapes] == [[[0, 0, 0, 1]], [[2]], [[3]]]
    assert [call["call_index"] for call in forward_shapes] == [0, 1, 2]
    assert all(call["use_cache"] is True for call in forward_shapes)
    assert all(call["elapsed_seconds"] >= 0 for call in forward_shapes)


@pytest.mark.parametrize("length", [20, 200])
def test_length_fixture_has_exact_physical_and_valid_tokens(length):
    input_ids, attention_mask = make_length_fixture(length)
    assert input_ids.shape == (1, length)
    assert attention_mask.shape == (1, length)
    assert attention_mask.sum().item() == length
    assert input_ids.min().item() >= 0
    assert input_ids.max().item() < 200


def test_one_case_config_preserves_pinned_identity_and_output_budget():
    config_path = Path("configs/cache-mechanics-v1.yaml")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config = load_experiment_config(config_path)
    assert config.max_new_tokens == 8
    assert config.max_prompt_tokens == 256
    assert config.repetitions == 5
    assert config.warmups_per_path == 1
    assert config.parity_case().id == "parity_billing"
    assert config.lengths == [20, 200]
    assert config.revision == "7ae557604adf67be50417f59c2c2f167def9a775"
    assert config.trust_remote_code is False
    assert raw["mutation"] == "physical_mask_length"


def test_physical_mask_length_mutation_changes_left_padded_position():
    model = tiny_model()
    state = prefill(
        model, torch.tensor([[3, 3, 11, 12]]), torch.tensor([[0, 0, 1, 1]]),
    )
    with trace_model_calls(model) as forward_shapes:
        physical_position_next_token(model, state, 20)
    assert forward_shapes[-1]["position_ids"] == [[4]]
    assert state.next_position.tolist() == [4]


def test_padded_mutation_violates_positions_even_if_tokens_tie():
    from evaluation.cache_mechanics import compare_padded_mutation

    report = compare_padded_mutation(tiny_model())
    assert report["position_invariant_holds"] is False
    assert report["padded_isolated_parity"] is True
    assert report["mutation"] == "physical_mask_length"
    assert report["padded"]["forward_shapes"]


@pytest.mark.parametrize("lengths", [(20,), (20, 200)])
def test_timing_summarizes_lengths_separately(lengths):
    report = measure_timing(tiny_model(), timing_config(lengths))
    assert report["lengths"] == list(lengths)
    assert len(report["pairs"]) == 5 * len(lengths)
    assert set(report["by_length"]) == {str(length) for length in lengths}
    assert all(summary["pairs"] == 5 for summary in report["by_length"].values())
    assert all(
        pair["logits_within_tolerance"]
        for pair in report["pairs"]
    )
    assert [pair["order"] for pair in report["pairs"][:5]] == [
        ["full_context", "cached"], ["cached", "full_context"],
        ["full_context", "cached"], ["cached", "full_context"],
        ["full_context", "cached"],
    ]
    assert all(pair["full_context"]["forward_shapes"] for pair in report["pairs"])
    assert report["warmups_per_path"] == 1
    assert "median_speedup" in report["summary"]


def test_timing_rejects_logits_outside_tolerance():
    pair = {
        "logits_within_tolerance": False,
        "full_context": {
            "token_ids": [1], "stop_reason": "eos", "generated_tokens": 1,
            "wall_seconds": 2.0,
        },
        "cached": {
            "token_ids": [1], "stop_reason": "eos", "generated_tokens": 1,
            "wall_seconds": 1.0,
        },
    }
    with pytest.raises(ValueError, match="timing logits differ"):
        summarize_timing([pair])


def test_first_step_eos_keeps_zero_tokens_and_actual_forward_counts():
    report = measure_timing(eos_model(), timing_config())
    pair = report["pairs"][0]
    assert pair["full_context"]["generated_tokens"] == 0
    assert pair["cached"]["generated_tokens"] == 0
    assert pair["full_context"]["forward_count"] == 1
    assert pair["cached"]["forward_count"] == 1
    assert pair["full_context"]["stop_reason"] == pair["cached"]["stop_reason"] == "eos"


def test_timing_report_rejects_wrong_lengths():
    with pytest.raises(ValueError, match="20 or 200"):
        measure_timing(tiny_model(), timing_config((21,)))
