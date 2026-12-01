"""Dependency-free finite-output token constraints for ticket decisions."""

from dataclasses import dataclass, field
import json
from typing import Literal

import torch

from egy_ticket_serving.config import get_settings
from egy_ticket_serving.contracts.policy import ReviewReason, RoutingLabel, UrgencyLabel


class ConstraintError(ValueError):
    pass


def canonical_outputs(task: Literal["routing", "urgency"]) -> list[str]:
    labels = RoutingLabel if task == "routing" else UrgencyLabel
    key = "route" if task == "routing" else "urgency"
    outputs = []
    for label in labels:
        for reason in ReviewReason:
            output = {key: label.value, "needs_review": reason is not ReviewReason.NONE, "review_reason": reason.value}
            outputs.append(json.dumps(output, ensure_ascii=False, separators=(",", ":")))
    return outputs


def maximum_output_tokens(tokenizer) -> int:
    return max(
        len(tokenizer.encode(text, add_special_tokens=False))
        for task in ("routing", "urgency") for text in canonical_outputs(task)
    )


@dataclass
class _TrieNode:
    children: dict[int, "_TrieNode"] = field(default_factory=dict)
    terminal: bool = False


class CanonicalOutputTrie:
    def __init__(self, tokenizer, task):
        self.root = _TrieNode()
        self.max_output_tokens = 0
        self.token_sequences: list[tuple[int, ...]] = []
        for text in canonical_outputs(task):
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            self.token_sequences.append(tuple(token_ids))
            self.max_output_tokens = max(self.max_output_tokens, len(token_ids))
            node = self.root
            for token_id in token_ids:
                node = node.children.setdefault(token_id, _TrieNode())
            node.terminal = True
        if not self.root.children:
            raise ConstraintError("tokenizer produced no valid output paths")

    def processor(self, prompt_length: int) -> "PrefixConstraintProcessor":
        return PrefixConstraintProcessor(self, prompt_length)


class PrefixConstraintProcessor:
    """A request-specific view of a compiled canonical-output trie."""

    def __init__(self, trie_or_tokenizer, task_or_prompt_length, prompt_length=None, prompt_lengths=None):
        if isinstance(trie_or_tokenizer, CanonicalOutputTrie):
            self.trie = trie_or_tokenizer
            self.task = None
            self.prompt_lengths = task_or_prompt_length
        else:
            self.trie = CanonicalOutputTrie(trie_or_tokenizer, task_or_prompt_length)
            self.task = task_or_prompt_length
            self.prompt_lengths = prompt_length
        self.eos_token_ids = get_settings().model.eos_token_ids

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if scores.ndim != 2 or input_ids.shape[0] != scores.shape[0]:
            raise ConstraintError("scores must have one row per input row")
        prompt_lengths = self.prompt_lengths
        if prompt_lengths is None:
            raise ConstraintError("prompt_lengths are required to identify generated tokens")
        lengths = [prompt_lengths] * input_ids.shape[0] if isinstance(prompt_lengths, int) else prompt_lengths
        if len(lengths) != input_ids.shape[0]:
            raise ConstraintError("prompt_lengths must match batch rows")
        allowed = torch.zeros_like(scores, dtype=torch.bool)
        for row, prompt_length in enumerate(lengths):
            node = self.trie.root
            for token_id in input_ids[row, prompt_length:].tolist():
                node = node.children.get(token_id)
                if node is None:
                    raise ConstraintError("generated tokens left the canonical-output trie")
            if node.terminal:
                for token_id in self.eos_token_ids:
                    if token_id < scores.shape[1]:
                        allowed[row, token_id] = True
            for token_id in node.children:
                allowed[row, token_id] = True
        return scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
