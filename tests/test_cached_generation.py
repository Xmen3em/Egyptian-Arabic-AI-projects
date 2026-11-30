from types import SimpleNamespace

import pytest
import torch
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config

from egy_ticket_serving.engine.cache import select_cache_rows
from egy_ticket_serving.engine.cached import decode_cached, prefill
from egy_ticket_serving.engine.generation import DecodeConfig


class TinyConfig(Qwen2Config):
    def __init__(self):
        super().__init__(
            hidden_size=8, intermediate_size=16, num_hidden_layers=1,
            num_attention_heads=1, num_key_value_heads=1, vocab_size=151700,
        )


class CachedStub:
    config = TinyConfig()

    def __init__(self, tokens=None):
        self.calls = []
        self.tokens = tokens or [20, 21, 151645]

    def __call__(self, input_ids, attention_mask, position_ids, cache, use_cache, logits_to_keep):
        self.calls.append({
            "input_ids": input_ids.clone(), "attention_mask": attention_mask.clone(),
            "position_ids": position_ids.clone(), "cache": cache,
            "use_cache": use_cache, "logits_to_keep": logits_to_keep,
        })
        if input_ids.shape[1] > 1:
            cache.update(
                torch.zeros((input_ids.shape[0], 1, input_ids.shape[1], 8)),
                torch.zeros((input_ids.shape[0], 1, input_ids.shape[1], 8)),
                0,
            )
        else:
            cache.update(
                torch.zeros((input_ids.shape[0], 1, 1, 8)),
                torch.zeros((input_ids.shape[0], 1, 1, 8)),
                0,
            )
        logits = torch.full((input_ids.shape[0], 1, 151700), -1000.0)
        token = self.tokens[min(len(self.calls) - 1, len(self.tokens) - 1)]
        logits[0, 0, token] = 1000.0
        return SimpleNamespace(logits=logits, cache=cache)


def test_prefill_uses_dynamic_cache_and_logical_positions():
    model = CachedStub()
    state = prefill(model, torch.tensor([[151643, 151643, 11, 12]]), torch.tensor([[0, 0, 1, 1]]))
    assert isinstance(state.cache, DynamicCache)
    assert model.calls[0]["use_cache"] is True
    assert model.calls[0]["position_ids"].tolist() == [[0, 0, 0, 1]]
    assert model.calls[0]["input_ids"].shape == (1, 4)
    assert state.next_position.tolist() == [1]


def test_cached_decode_appends_real_mask_and_position_not_physical_length():
    model = CachedStub()
    trace = decode_cached(
        model, torch.tensor([[151643, 151643, 11, 12]]), torch.tensor([[0, 0, 1, 1]]),
        DecodeConfig(max_new_tokens=2),
    )
    assert trace.token_ids == [20, 21]
    assert trace.forward_count == 2
    assert model.calls[1]["input_ids"].shape == (1, 1)
    assert model.calls[1]["position_ids"].tolist() == [[2]]
    assert model.calls[1]["attention_mask"].shape == (1, 5)
    assert model.calls[1]["cache"] is model.calls[0]["cache"]
    assert trace.prefill_seconds >= 0
    assert trace.ttft_seconds >= trace.prefill_seconds
    assert trace.total_decode_seconds >= trace.ttft_seconds


def test_left_padded_and_unpadded_stub_decode_match():
    padded = CachedStub()
    isolated = CachedStub()
    left = decode_cached(padded, torch.tensor([[151643, 151643, 11, 12]]), torch.tensor([[0, 0, 1, 1]]), DecodeConfig(max_new_tokens=2))
    plain = decode_cached(isolated, torch.tensor([[11, 12]]), torch.tensor([[1, 1]]), DecodeConfig(max_new_tokens=2))
    assert left.token_ids == plain.token_ids
    assert padded.calls[0]["position_ids"].tolist() == [[0, 0, 0, 1]]
    assert isolated.calls[0]["position_ids"].tolist() == [[0, 1]]


def test_eos_first_step_returns_empty_output():
    model = CachedStub(tokens=[151645])
    trace = decode_cached(model, torch.tensor([[11, 12]]), torch.tensor([[1, 1]]), DecodeConfig(max_new_tokens=1))
    assert trace.token_ids == []
    assert trace.stop_reason == "eos"
    assert trace.forward_count == 1


def test_streaming_callback_receives_visible_tokens_in_order():
    model = CachedStub(tokens=[20, 21, 151645])
    emitted = []
    trace = decode_cached(
        model, torch.tensor([[11, 12]]), torch.tensor([[1, 1]]),
        DecodeConfig(max_new_tokens=4), on_token=lambda step: emitted.append(step.token_id),
    )
    assert trace.token_ids == [20, 21]
    assert emitted == [20, 21]
    assert trace.prefill_seconds >= 0
    assert trace.steps[-1].logits.shape == torch.Size([151700])


def test_cancellation_between_forwards_preserves_partial_trace():
    model = CachedStub(tokens=[20, 21, 151645])
    cancelled = []
    trace = decode_cached(
        model, torch.tensor([[11, 12]]), torch.tensor([[1, 1]]),
        DecodeConfig(max_new_tokens=4),
        should_cancel=lambda: bool(cancelled),
        on_token=lambda step: cancelled.append(step.token_id),
    )
    assert trace.token_ids == [20]
    assert trace.stop_reason == "cancelled"
    assert trace.forward_count == 1
    assert len(model.calls) == 1


def test_cancellation_before_prefill_avoids_model_call():
    model = CachedStub()
    trace = decode_cached(
        model, torch.tensor([[11, 12]]), torch.tensor([[1, 1]]),
        DecodeConfig(max_new_tokens=2), should_cancel=lambda: True,
    )
    assert trace.token_ids == []
    assert trace.stop_reason == "cancelled"
    assert trace.forward_count == 0
    assert model.calls == []


def test_multi_row_input_is_rejected_in_single_request_engine():
    model = CachedStub()
    with pytest.raises(ValueError, match="one request"):
        decode_cached(model, torch.tensor([[11, 12], [11, 12]]), torch.tensor([[1, 1], [1, 1]]), DecodeConfig())


def test_public_cache_row_selection_preserves_selected_rows():
    cache = DynamicCache(config=TinyConfig())
    cache.update(torch.arange(16).reshape(2, 1, 2, 4).float(), torch.ones((2, 1, 2, 4)), 0)
    select_cache_rows(cache, torch.tensor([1]))
    selected = cache.layers[0].keys
    assert selected.shape == (1, 1, 2, 4)
    assert selected[0, 0, 0].tolist() == [8, 9, 10, 11]
