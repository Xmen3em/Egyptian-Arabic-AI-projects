from pathlib import Path

import pytest
import torch
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM
import yaml

from egy_ticket_serving.engine.cached import decode_cached
from egy_ticket_serving.engine.generation import DecodeConfig
from evaluation.cache_mechanics import load_experiment_config, make_length_fixture, trace_model_calls


def tiny_model():
    torch.manual_seed(42)
    return Qwen2ForCausalLM(Qwen2Config(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, vocab_size=200,
        max_position_embeddings=64,
    )).eval()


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
    assert not hasattr(model, "forward_shapes")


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
    assert [case.id for case in config.cases] == ["parity_billing"]
    assert config.lengths == [20, 200]
    assert config.revision == "7ae557604adf67be50417f59c2c2f167def9a775"
    assert config.trust_remote_code is False
    assert raw["mutation"] == "physical_mask_length"
