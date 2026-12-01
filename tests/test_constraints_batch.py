"""Left-padded, mixed-length, mixed-task batches under the canonical-output constraint."""

import pytest
import torch

from egy_ticket_serving.config import get_settings
from egy_ticket_serving.engine.constraints import (
    CanonicalOutputTrie,
    ConstraintError,
    PrefixConstraintProcessor,
    canonical_outputs,
)
from egy_ticket_serving.prompts import parse_routing, parse_urgency


SHORTEST = '{"route":"OTHER","needs_review":false,"review_reason":""}'  # 14 tokens
LONGEST = '{"route":"RETURNS","needs_review":true,"review_reason":"safety_hazard"}'  # 19 tokens
URGENCY_TARGET = '{"urgency":"HIGH","needs_review":true,"review_reason":"multiple_intents"}'


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer
    pinned = get_settings().model
    return AutoTokenizer.from_pretrained(pinned.model_id, revision=pinned.revision, local_files_only=True, trust_remote_code=False)


@pytest.fixture(scope="module")
def tries(tokenizer):
    return {task: CanonicalOutputTrie(tokenizer, task) for task in ("routing", "urgency")}


def left_pad(prompts, pad_id):
    width = max(len(prompt) for prompt in prompts)
    ids = torch.tensor([[pad_id] * (width - len(prompt)) + prompt for prompt in prompts])
    mask = torch.tensor([[0] * (width - len(prompt)) + [1] * len(prompt) for prompt in prompts])
    return ids, mask


def scripted_greedy(processor, input_ids, targets, vocabulary, pad_id, eos_id, max_new_tokens=24, adversarial=()):
    """HF-style greedy loop: finished rows keep receiving ``pad_id`` while others decode.

    Each row's scorer prefers its target's next token; rows listed in ``adversarial``
    prefer an off-trie token so only the constraint keeps them valid.
    """
    finished = [False] * len(targets)
    generated = [[] for _ in targets]
    for _ in range(max_new_tokens):
        scores = torch.zeros((len(targets), vocabulary))
        for row, target in enumerate(targets):
            step = len(generated[row])
            preferred = target[step] if step < len(target) else eos_id
            scores[row, preferred] = 10.0
            if row in adversarial:
                scores[row, 0] = 50.0
        masked = processor(input_ids, scores)
        next_tokens = masked.argmax(dim=-1).tolist()
        for row in range(len(targets)):
            token = pad_id if finished[row] else next_tokens[row]
            if not finished[row]:
                if token in get_settings().model.eos_token_ids:
                    finished[row] = True
                else:
                    generated[row].append(token)
            next_tokens[row] = token
        input_ids = torch.cat([input_ids, torch.tensor(next_tokens).unsqueeze(1)], dim=1)
        if all(finished):
            break
    return generated, finished


def test_three_left_padded_rows_with_different_prompts_reach_their_own_outputs(tokenizer, tries):
    texts = [SHORTEST, LONGEST, '{"route":"BILLING","needs_review":false,"review_reason":""}']
    targets = [tokenizer.encode(text, add_special_tokens=False) for text in texts]
    assert (len(targets[0]), len(targets[1])) == (14, 19)
    pad_id = get_settings().model.pad_token_id
    input_ids, mask = left_pad([[11] * 3, [12] * 9, [13] * 6], pad_id)
    processor = PrefixConstraintProcessor.from_attention_mask([tries["routing"]] * 3, mask)
    generated, finished = scripted_greedy(processor, input_ids, targets, len(tokenizer), pad_id, get_settings().model.eos_token_ids[0])
    assert all(finished)
    assert [tokenizer.decode(row) for row in generated] == texts


def test_mixed_task_batch_with_shortest_longest_and_urgency_rows(tokenizer, tries):
    texts = [SHORTEST, LONGEST, URGENCY_TARGET]
    targets = [tokenizer.encode(text, add_special_tokens=False) for text in texts]
    pad_id = get_settings().model.pad_token_id
    input_ids, mask = left_pad([[11] * 7, [12] * 2, [13] * 5], pad_id)
    processor = PrefixConstraintProcessor.from_attention_mask([tries["routing"], tries["routing"], tries["urgency"]], mask)
    generated, finished = scripted_greedy(processor, input_ids, targets, len(tokenizer), pad_id, get_settings().model.eos_token_ids[0])
    assert all(finished)
    decoded = [tokenizer.decode(row) for row in generated]
    assert decoded == texts
    parse_routing(decoded[0]), parse_routing(decoded[1]), parse_urgency(decoded[2])


@pytest.mark.parametrize("pad_id", [151643, 0], ids=["pad_equals_eos", "pad_differs_from_eos"])
def test_early_finished_row_does_not_corrupt_running_rows(tokenizer, tries, pad_id):
    """The 14-token row stops five steps before the 19-token row; its pad tail must be ignored."""
    targets = [tokenizer.encode(text, add_special_tokens=False) for text in (SHORTEST, LONGEST)]
    input_ids, mask = left_pad([[11] * 4, [12] * 8], pad_id)
    processor = PrefixConstraintProcessor.from_attention_mask([tries["routing"]] * 2, mask)
    generated, finished = scripted_greedy(processor, input_ids, targets, len(tokenizer), pad_id, get_settings().model.eos_token_ids[0])
    assert finished == [True, True]
    assert [tokenizer.decode(row) for row in generated] == [SHORTEST, LONGEST]


@pytest.mark.parametrize("pad_id", [151643, 0], ids=["pad_equals_eos", "pad_differs_from_eos"])
def test_pre_existing_calling_convention_survives_an_early_finished_row(tokenizer, tries, pad_id):
    """Uses only the per-row list API that existed before; finished rows used to raise."""
    targets = [tokenizer.encode(text, add_special_tokens=False) for text in (SHORTEST, LONGEST)]
    input_ids, mask = left_pad([[11] * 4, [12] * 8], pad_id)
    padded_starts = [int((1 - row).sum() + row.sum()) for row in mask]
    processor = tries["routing"].processor(padded_starts)
    generated, finished = scripted_greedy(processor, input_ids, targets, len(tokenizer), pad_id, get_settings().model.eos_token_ids[0])
    assert finished == [True, True]
    assert [tokenizer.decode(row) for row in generated] == [SHORTEST, LONGEST]


def test_adversarial_row_is_forced_onto_a_valid_output_without_affecting_neighbors(tokenizer, tries):
    targets = [tokenizer.encode(text, add_special_tokens=False) for text in (SHORTEST, LONGEST)]
    pad_id = get_settings().model.pad_token_id
    input_ids, mask = left_pad([[11] * 4, [12] * 8], pad_id)
    processor = PrefixConstraintProcessor.from_attention_mask([tries["routing"]] * 2, mask)
    generated, finished = scripted_greedy(processor, input_ids, targets, len(tokenizer), pad_id, get_settings().model.eos_token_ids[0], adversarial={0})
    assert all(finished)
    assert tokenizer.decode(generated[0]) in canonical_outputs("routing")
    assert tokenizer.decode(generated[1]) == LONGEST


def test_generated_prefix_never_comes_from_batch_width_alone(tries):
    """A right-aligned row's start is its mask boundary, not input_ids.shape[1]."""
    mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]])
    processor = PrefixConstraintProcessor.from_attention_mask([tries["routing"]] * 2, mask)
    assert processor.generation_starts == [4, 4]
    with pytest.raises(ConstraintError, match="left-padded"):
        PrefixConstraintProcessor.from_attention_mask([tries["routing"]], torch.tensor([[1, 1, 0, 0]]))


def test_single_row_int_prompt_length_is_unchanged(tries):
    processor = tries["routing"].processor(2)
    assert processor.generation_starts == [2]
    scores = torch.zeros((1, 200000))
    masked = processor(torch.tensor([[5, 6]]), scores)
    allowed = (masked[0] == 0).nonzero().flatten().tolist()
    assert allowed == sorted(tries["routing"].root.children)


def test_same_prompt_alone_and_inside_padded_batch_gives_same_output(tokenizer, tries):
    """Real pinned model through Transformers generate with left padding."""
    from transformers import AutoModelForCausalLM
    from egy_ticket_serving.prompts import render_prompt

    pinned = get_settings().model
    model = AutoModelForCausalLM.from_pretrained(
        pinned.model_id, revision=pinned.revision, dtype=torch.float32,
        local_files_only=True, trust_remote_code=False, attn_implementation="eager",
    ).eval()
    cases = [
        ("routing", "الفاتورة فيها مبلغ زيادة عن المعروض."),
        ("urgency", "اتخصم مني مرتين ومحدش رد عليا من امبارح والموضوع ده مش مقبول خالص"),
        ("routing", "el shipment lessa fel branch?"),
    ]
    prompts = [render_prompt(tokenizer, task, text) for task, text in cases]
    kwargs = {"do_sample": False, "max_new_tokens": get_settings().constrained_max_new_tokens,
              "eos_token_id": list(pinned.eos_token_ids), "pad_token_id": pinned.pad_token_id,
              "temperature": None, "top_p": None, "top_k": None}

    alone = []
    for (task, _), prompt in zip(cases, prompts):
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        processor = PrefixConstraintProcessor.from_attention_mask([tries[task]], inputs["attention_mask"])
        with torch.inference_mode():
            out = model.generate(**inputs, logits_processor=[processor], **kwargs)
        alone.append(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))

    tokenizer.padding_side = "left"
    try:
        batch = tokenizer(prompts, return_tensors="pt", add_special_tokens=False, padding=True)
    finally:
        tokenizer.padding_side = "right"
    assert len({int(length) for length in batch["attention_mask"].sum(-1)}) == 3
    processor = PrefixConstraintProcessor.from_attention_mask([tries[task] for task, _ in cases], batch["attention_mask"])
    with torch.inference_mode():
        out = model.generate(**batch, logits_processor=[processor], **kwargs)
    batched = [tokenizer.decode(row[batch["input_ids"].shape[1]:], skip_special_tokens=True) for row in out]
    assert batched == alone
    for (task, _), text in zip(cases, batched):
        assert text in canonical_outputs(task)
