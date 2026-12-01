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

    def processor(self, prompt_lengths) -> "PrefixConstraintProcessor":
        """``prompt_lengths``: padded start index (int for every row, or one per row)."""
        return PrefixConstraintProcessor(self, prompt_lengths)


class PrefixConstraintProcessor:
    """Per-row view of compiled canonical-output tries for single rows or left-padded batches.

    ``prompt_lengths`` is the **padded start index** of each row: the position in that
    row of ``input_ids`` where its first generated token is written (real prompt tokens
    plus any left padding). Build batches with ``from_attention_mask`` so the start is
    derived from the prompt attention mask rather than assumed from the batch width.
    An ``int`` applies the same start to every row (the single-row case).

    Once a row has emitted EOS from a terminal trie node it is finished: later tokens
    in that row (Transformers appends ``pad_token_id``) are ignored, and only pad/EOS
    stay allowed, so a finished row cannot corrupt rows still decoding.
    """

    def __init__(self, trie_or_tokenizer, task_or_prompt_length, prompt_length=None, prompt_lengths=None):
        if isinstance(trie_or_tokenizer, CanonicalOutputTrie):
            self.tries = [trie_or_tokenizer]
            self.task = None
            self.prompt_lengths = task_or_prompt_length
        elif isinstance(trie_or_tokenizer, (list, tuple)):
            if not trie_or_tokenizer or not all(isinstance(trie, CanonicalOutputTrie) for trie in trie_or_tokenizer):
                raise ConstraintError("per-row tries must be CanonicalOutputTrie instances")
            self.tries = list(trie_or_tokenizer)
            self.task = None
            self.prompt_lengths = task_or_prompt_length
        else:
            self.tries = [CanonicalOutputTrie(trie_or_tokenizer, task_or_prompt_length)]
            self.task = task_or_prompt_length
            self.prompt_lengths = prompt_length
        settings = get_settings().model
        self.eos_token_ids = settings.eos_token_ids
        self.pad_token_id = settings.pad_token_id

    @property
    def trie(self) -> "CanonicalOutputTrie":
        return self.tries[0]

    @classmethod
    def from_attention_mask(cls, tries, attention_mask: torch.Tensor) -> "PrefixConstraintProcessor":
        """Derive each row's padded start index from a left-padded prompt attention mask."""
        if attention_mask.ndim != 2:
            raise ConstraintError("attention_mask must be rank-2")
        tries = list(tries) if isinstance(tries, (list, tuple)) else [tries]
        if len(tries) not in (1, attention_mask.shape[0]):
            raise ConstraintError("need one trie, or one trie per batch row")
        starts = []
        for row in attention_mask.tolist():
            real = [index for index, value in enumerate(row) if value]
            if not real:
                raise ConstraintError("each row must contain at least one real prompt token")
            if real != list(range(real[0], len(row))):
                raise ConstraintError("prompt rows must be left-padded with contiguous real tokens")
            starts.append(len(row))
        return cls(tries, starts)

    @property
    def generation_starts(self) -> list[int]:
        lengths = self.prompt_lengths
        return [lengths] if isinstance(lengths, int) else list(lengths)

    def _row_plan(self, rows: int):
        if self.prompt_lengths is None:
            raise ConstraintError("prompt_lengths are required to identify generated tokens")
        starts = self.generation_starts
        if len(starts) == 1 and isinstance(self.prompt_lengths, int):
            starts = starts * rows
        if len(starts) != rows:
            raise ConstraintError("prompt_lengths must match batch rows")
        tries = self.tries * rows if len(self.tries) == 1 else self.tries
        if len(tries) != rows:
            raise ConstraintError("tries must match batch rows")
        return starts, tries

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        return self.apply(input_ids, scores)

    def apply(self, input_ids: torch.Tensor, scores: torch.Tensor, rows=None) -> torch.Tensor:
        """Mask ``rows`` (default: all); other rows' scores pass through unchanged.

        A caller that stops a row for its own reasons (token budget, cancellation)
        excludes it here, because its later pad tokens are not a canonical prefix.
        """
        if scores.ndim != 2 or input_ids.shape[0] != scores.shape[0]:
            raise ConstraintError("scores must have one row per input row")
        starts, tries = self._row_plan(input_ids.shape[0])
        selected = range(input_ids.shape[0]) if rows is None else rows
        allowed = torch.ones_like(scores, dtype=torch.bool)
        for row in selected:
            allowed[row] = False
        for row in selected:
            start, trie = starts[row], tries[row]
            node = trie.root
            finished = False
            for token_id in input_ids[row, start:].tolist():
                if node.terminal and token_id in self.eos_token_ids:
                    finished = True
                    break
                node = node.children.get(token_id)
                if node is None:
                    raise ConstraintError("generated tokens left the canonical-output trie")
            if finished:
                for token_id in (self.pad_token_id, *self.eos_token_ids):
                    if token_id < scores.shape[1]:
                        allowed[row, token_id] = True
                continue
            if node.terminal:
                for token_id in self.eos_token_ids:
                    if token_id < scores.shape[1]:
                        allowed[row, token_id] = True
            for token_id in node.children:
                allowed[row, token_id] = True
        return scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
