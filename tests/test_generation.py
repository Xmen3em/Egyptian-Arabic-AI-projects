from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError

from egy_ticket_serving.engine.generation import DecodeConfig, decode_full_context


class PrefixModel:
    def __init__(self, tokens, vocab_size=151700):
        self.tokens = tokens
        self.vocab_size = vocab_size
        self.calls = []

    def __call__(self, input_ids, attention_mask, use_cache, logits_to_keep, position_ids=None):
        self.calls.append({
            "input_ids": input_ids.clone(), "attention_mask": attention_mask.clone(),
            "position_ids": None if position_ids is None else position_ids.clone(),
            "use_cache": use_cache, "logits_to_keep": logits_to_keep,
        })
        logits = torch.full((input_ids.shape[0], 1, self.vocab_size), -1000.0)
        index = input_ids.shape[1] - 1 if attention_mask[0, 0].item() == 0 else len(self.calls) - 1
        token = self.tokens[min(index, len(self.tokens) - 1)]
        logits[0, 0, token] = 1000.0
        return SimpleNamespace(logits=logits, cache=None)


def inputs():
    return torch.tensor([[11, 12]]), torch.tensor([[1, 1]])


def test_full_context_appends_each_selected_token_and_respects_cap():
    model = PrefixModel([20, 21, 151645])
    ids, mask = inputs()
    trace = decode_full_context(model, ids, mask, DecodeConfig(max_new_tokens=2))
    assert trace.token_ids == [20, 21]
    assert trace.stop_reason == "max_new_tokens"
    assert trace.forward_count == 2
    assert model.calls[1]["input_ids"].tolist() == [[11, 12, 20]]
    assert model.calls[1]["attention_mask"].tolist() == [[1, 1, 1]]
    assert all(call["use_cache"] is False for call in model.calls)
    assert all(call["logits_to_keep"] == 1 for call in model.calls)
    assert [step.sequence for step in trace.steps] == [0, 1]
    assert trace.steps[-1].logits.shape == torch.Size([151700])
    assert trace.prefill_seconds >= 0
    assert trace.ttft_seconds >= 0
    assert trace.total_decode_seconds >= sum(step.elapsed_seconds for step in trace.steps)


def test_eos_on_first_step_is_empty_and_not_visible():
    model = PrefixModel([151645])
    trace = decode_full_context(model, *inputs(), DecodeConfig())
    assert trace.token_ids == []
    assert trace.steps == []
    assert trace.forward_count == 1
    assert trace.stop_reason == "eos"


@pytest.mark.parametrize("eos_id", [151645, 151643])
def test_both_eos_ids_stop_without_including_eos(eos_id):
    model = PrefixModel([20, eos_id, 21])
    trace = decode_full_context(model, *inputs(), DecodeConfig())
    assert trace.token_ids == [20]
    assert trace.forward_count == 2
    assert trace.stop_reason == "eos"


def test_padding_selects_last_real_position_not_physical_last_position():
    model = PrefixModel([20])
    ids = torch.tensor([[151643, 11, 12]])
    mask = torch.tensor([[0, 1, 1]])
    trace = decode_full_context(model, ids, mask, DecodeConfig(max_new_tokens=1))
    assert trace.token_ids == [20]
    assert model.calls[0]["attention_mask"].tolist() == [[0, 1, 1]]
    assert model.calls[0]["position_ids"].tolist() == [[0, 0, 1]]


@pytest.mark.parametrize(("ids", "mask", "config"), [
    (torch.tensor([]), torch.tensor([[1]]), DecodeConfig()),
    (torch.tensor([[]]), torch.tensor([[]]), DecodeConfig()),
    (torch.tensor([[1, 2]]), torch.tensor([[1]]), DecodeConfig()),
    (torch.tensor([[1, 2]]), torch.tensor([[0, 0]]), DecodeConfig()),
])
def test_invalid_tensor_shapes_are_rejected_before_forward(ids, mask, config):
    model = PrefixModel([20])
    with pytest.raises(ValueError):
        decode_full_context(model, ids, mask, config)
    assert model.calls == []


def test_output_cap_must_be_within_runtime_bounds():
    with pytest.raises(ValidationError):
        DecodeConfig(max_new_tokens=0)
    with pytest.raises(ValidationError):
        DecodeConfig(max_new_tokens=65)


def test_model_failure_propagates_without_fake_completion():
    class FailedModel:
        def __call__(self, **kwargs):
            raise RuntimeError("forward failed")

    with pytest.raises(RuntimeError, match="forward failed"):
        decode_full_context(FailedModel(), *inputs(), DecodeConfig())
