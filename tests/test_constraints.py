import json

import pytest
import torch

from egy_ticket_serving.engine.constraints import (
    ConstraintError,
    PrefixConstraintProcessor,
    canonical_outputs,
    maximum_output_tokens,
)
from egy_ticket_serving.prompts import ROUTING_SYSTEM, URGENCY_SYSTEM, parse_routing, parse_urgency
from egy_ticket_serving.config import get_settings
MODEL_ID, MODEL_REVISION = get_settings().model.model_id, get_settings().model.revision


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=True, trust_remote_code=False)


def test_only_consistent_label_and_reason_combinations_are_canonical():
    routing = canonical_outputs("routing")
    urgency = canonical_outputs("urgency")
    assert len(routing) == len(set(routing)) == 25
    assert len(urgency) == len(set(urgency)) == 15
    for text in routing:
        parsed = parse_routing(text)
        assert set(parsed) == {"route", "needs_review", "review_reason"}
        assert (parsed["review_reason"] == "") is (not parsed["needs_review"])
        assert '"route":' in text.split('"needs_review"')[0]
    for text in urgency:
        parsed = parse_urgency(text)
        assert set(parsed) == {"urgency", "needs_review", "review_reason"}
        assert (parsed["review_reason"] == "") is (not parsed["needs_review"])
    assert maximum_output_tokens(tokenizer()) == 19


def test_real_tokenizer_trie_allows_only_canonical_prefixes_and_final_eos():
    pinned = tokenizer()
    outputs = canonical_outputs("routing")
    encoded = [pinned.encode(text, add_special_tokens=False) for text in outputs]
    assert [pinned.decode(ids, skip_special_tokens=False) for ids in encoded] == outputs
    chosen = max(encoded, key=len)
    prompt_length = 3
    prefix = []
    for position in range(len(chosen)):
        processor = PrefixConstraintProcessor(pinned, "routing", prompt_length=prompt_length)
        scores = torch.zeros((1, pinned.vocab_size))
        constrained = processor(torch.tensor([[10] * prompt_length + prefix]), scores)
        expected = {ids[position] for ids in encoded if len(ids) > position and ids[:position] == prefix}
        if not expected:
            raise AssertionError("chosen canonical prefix ended before all its tokens")
        assert {index for index in range(pinned.vocab_size) if constrained[0, index] == 0} == expected
        prefix.append(chosen[position])
    assert constrained.device == scores.device
    scores = torch.zeros((1, 151646))
    constrained = processor(torch.tensor([[10] * prompt_length + prefix]), scores)
    assert constrained[0, 151645] == 0 and constrained[0, 151643] == 0
    assert sum(constrained[0] == 0) == 2


def test_processor_tracks_independent_rows():
    class TinyTokenizer:
        vocab_size = 20
        def encode(self, text, add_special_tokens):
            if text.startswith('{"route":"BILLING"'):
                return [2, 3]
            return [2, 4]
    processor = PrefixConstraintProcessor(TinyTokenizer(), "routing", prompt_length=[2, 2])
    processor.eos_token_ids = (0, 1)
    scores = torch.zeros((2, 20))
    processed = processor(torch.tensor([[9, 0, 2], [8, 7, 2]]), scores)
    assert processed[0, 3] == 0 and processed[0, 4] == 0
    processor.prompt_lengths = 1
    with pytest.raises(ConstraintError):
        processor(torch.tensor([[1, 99]]), torch.zeros((1, 20)))


def test_processor_supports_transformers_generate_calling_convention():
    from transformers import LogitsProcessorList
    pinned = tokenizer()
    candidate = canonical_outputs("routing")[0]
    processor = PrefixConstraintProcessor(pinned, "routing", prompt_length=2)
    prompt = torch.tensor([[11, 12]])
    for token_id in pinned.encode(candidate, add_special_tokens=False):
        scores = torch.full((1, pinned.vocab_size), -1.0)
        scores[0, token_id] = 1.0
        scores[0, 0] = 100.0
        processed = LogitsProcessorList([processor])(torch.cat([prompt, torch.tensor([[token_id]])], dim=1)[:, :-1], scores)
        assert int(processed.argmax()) == token_id
        prompt = torch.cat([prompt, torch.tensor([[token_id]])], dim=1)


def test_prompts_require_json_empty_string_and_show_valid_example():
    for prompt in (ROUTING_SYSTEM, URGENCY_SYSTEM):
        assert 'the empty JSON string ""' in prompt
        assert "exactly one of multiple_intents, insufficient_information, outside_policy, safety_hazard" in prompt
        assert "empty string" not in prompt
        assert "Example output:" in prompt
