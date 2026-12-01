"""Static left-padded batch decoding with per-row stopping, cancellation, and errors.

All rows are prefilled together, then decoded one token per forward for the whole
batch. A row stops on EOS, on its own ``max_new_tokens``, on cancellation, or when
its token callback raises; stopped rows keep receiving ``pad_token_id`` (ignored)
while the other rows continue. A prefill failure is isolated by bisecting the
batch, so one bad request cannot fail its neighbours before any token is sent.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import time

import torch

from egy_ticket_serving.engine.cached import forward_batch_tokens, prefill
from egy_ticket_serving.engine.constraints import PrefixConstraintProcessor
from egy_ticket_serving.engine.generation import DecodeTrace, TokenStep


@dataclass
class BatchRow:
    input_ids: torch.Tensor  # (1, prompt_length), no padding
    attention_mask: torch.Tensor
    max_new_tokens: int
    trie: object | None = None
    on_token: Callable[[TokenStep], None] | None = None
    should_cancel: Callable[[], bool] | None = None


@dataclass
class RowOutcome:
    trace: DecodeTrace | None = None
    error: Exception | None = None
    token_ids: list[int] = field(default_factory=list)
    steps: list[TokenStep] = field(default_factory=list)


def left_pad(rows: Sequence[BatchRow], pad_token_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(row.input_ids.shape[1] for row in rows)
    ids = torch.full((len(rows), width), pad_token_id, dtype=rows[0].input_ids.dtype)
    mask = torch.zeros((len(rows), width), dtype=rows[0].attention_mask.dtype)
    for index, row in enumerate(rows):
        length = row.input_ids.shape[1]
        ids[index, width - length:] = row.input_ids[0]
        mask[index, width - length:] = row.attention_mask[0]
    return ids, mask


def decode_batch(model, rows: Sequence[BatchRow], *, pad_token_id: int, eos_token_ids: Sequence[int]) -> list[RowOutcome]:
    if not rows:
        return []
    started = time.perf_counter()
    try:
        ids, mask = left_pad(rows, pad_token_id)
        state, prefill_seconds = prefill(model, ids, mask, with_timing=True)
    except Exception as exc:
        if len(rows) == 1:
            return [RowOutcome(error=exc)]
        middle = len(rows) // 2
        kwargs = {"pad_token_id": pad_token_id, "eos_token_ids": eos_token_ids}
        return decode_batch(model, rows[:middle], **kwargs) + decode_batch(model, rows[middle:], **kwargs)
    tries = [row.trie for row in rows]
    if any(trie is not None for trie in tries) and not all(trie is not None for trie in tries):
        raise ValueError("a batch must be all constrained or all unconstrained")
    processor = PrefixConstraintProcessor.from_attention_mask(tries, mask) if tries[0] is not None else None

    outcomes = [RowOutcome() for _ in rows]
    stop = [None] * len(rows)
    finished_at = [None] * len(rows)
    forward_count = 1
    history = ids
    logits = state.next_logits
    budget = max(row.max_new_tokens for row in rows)
    for sequence in range(budget):
        for index, row in enumerate(rows):
            if stop[index] is None and row.should_cancel is not None and row.should_cancel():
                stop[index] = "cancelled"
        active = [index for index in range(len(rows)) if stop[index] is None]
        for index in range(len(rows)):
            if stop[index] is not None and finished_at[index] is None:
                finished_at[index] = time.perf_counter()
        if not active:
            break
        step_started = time.perf_counter()
        if sequence > 0:
            try:
                logits = forward_batch_tokens(model, state, history[:, -1])
            except Exception as exc:
                for index in active:
                    outcomes[index].error = exc
                    stop[index] = "error"
                    finished_at[index] = time.perf_counter()
                break
            forward_count += 1
        if processor is not None:
            logits = processor.apply(history, logits, rows=active)
        chosen = logits.argmax(dim=-1).tolist()
        appended = [pad_token_id] * len(rows)
        for index in active:
            token = int(chosen[index])
            row = rows[index]
            appended[index] = token
            if token in eos_token_ids:
                stop[index] = "eos"
                continue
            step = TokenStep(token_id=token, sequence=sequence, elapsed_seconds=time.perf_counter() - step_started)
            outcomes[index].token_ids.append(token)
            outcomes[index].steps.append(step)
            if row.on_token is not None:
                try:
                    row.on_token(step)
                except Exception as exc:
                    outcomes[index].error = exc
                    stop[index] = "error"
                    continue
            if len(outcomes[index].token_ids) >= row.max_new_tokens:
                stop[index] = "max_new_tokens"
        history = torch.cat([history, torch.tensor(appended, dtype=history.dtype).unsqueeze(1)], dim=1)
    ended = time.perf_counter()
    for index, outcome in enumerate(outcomes):
        reason = stop[index] or "max_new_tokens"
        outcome.trace = DecodeTrace(
            outcome.token_ids, outcome.steps, forward_count, reason, prefill_seconds, None,
            (finished_at[index] or ended) - started,
        )
    return outcomes
