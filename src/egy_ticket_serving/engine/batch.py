"""Single-row phase scheduler with public DynamicCache lifecycle operations."""

from dataclasses import dataclass
import time

import torch

from egy_ticket_serving.config import get_settings
from egy_ticket_serving.contracts.api import AdmissionError, TriageRequest
from egy_ticket_serving.engine.cache import CacheState, select_cache_rows
from egy_ticket_serving.engine.cached import forward_next_token, prefill
from egy_ticket_serving.engine.generation import DecodeTrace, TokenStep


@dataclass
class BatchRow:
    request: TriageRequest
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    logical_length: int
    token_ids: list[int]
    last_token: int | None = None


class BatchState:
    """Own row/cache state; model execution is always one row in this pass."""

    def __init__(self, max_batch_rows: int = 1, max_batch_tokens: int | None = None):
        self.max_batch_rows = max_batch_rows
        self.max_batch_tokens = get_settings().serving.max_prompt_tokens if max_batch_tokens is None else max_batch_tokens
        self.rows: dict[str, BatchRow] = {}
        self.row_order: list[str] = []
        self.cache = None
        self.cache_state = None
        self.prefill_seconds = 0.0
        self.forward_count = 0
        self.next_logits = None
        self.logits_processor = None
        self.on_emit = None

    @property
    def active_request_ids(self):
        return list(self.row_order)

    @property
    def reserved_tokens(self):
        return sum(row.input_ids.shape[1] + row.request.max_output_tokens for row in self.rows.values())

    @property
    def logical_lengths(self):
        return {request_id: self.rows[request_id].logical_length for request_id in self.row_order}

    @property
    def occupied_tokens(self):
        return sum(row.logical_length for row in self.rows.values())

    def admit(self, request: TriageRequest, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        request_id = request.request_id
        if request_id in self.rows:
            raise AdmissionError("duplicate_request_id", "duplicate scheduler request ID")
        required = input_ids.shape[1] + request.max_output_tokens
        if len(self.rows) >= self.max_batch_rows:
            raise RuntimeError("one-row scheduler cannot admit a second active row")
        if self.reserved_tokens + required > self.max_batch_tokens:
            raise AdmissionError("context_budget_exceeded", "scheduler token budget exceeded")
        self.rows[request_id] = BatchRow(request, input_ids, attention_mask, input_ids.shape[1], [])
        self.row_order.append(request_id)

    def prefill(self, model):
        if len(self.row_order) != 1 or self.cache_state is not None:
            raise ValueError("this pass prefills exactly one new row")
        row = self.rows[self.row_order[0]]
        self.cache_state, self.prefill_seconds = prefill(
            model, row.input_ids, row.attention_mask, with_timing=True,
        )
        self.cache = self.cache_state.cache
        self.next_logits = self.cache_state.next_logits
        self.forward_count = 1

    def step(self, model):
        row = self.rows[self.row_order[0]]
        if self.cache_state is None:
            raise RuntimeError("scheduler step requires prefill")
        if row.last_token is not None:
            self.next_logits = forward_next_token(model, self.cache_state, row.last_token)
            self.forward_count += 1
        return int(self.next_logits[0].argmax(dim=-1).item())

    def sample(self):
        row = self.rows[self.row_order[0]]
        logits = self.next_logits
        if self.logits_processor is not None:
            current_ids = torch.cat([row.input_ids, torch.tensor([row.token_ids], dtype=row.input_ids.dtype)], dim=1)
            logits = self.logits_processor(current_ids, logits)
        token = int(logits[0].argmax(dim=-1).item())
        if token in get_settings().model.eos_token_ids:
            return "eos"
        row.last_token = token
        row.token_ids.append(token)
        row.logical_length += 1
        return token

    def emit(self):
        row = self.rows[self.row_order[0]]
        if row.last_token is None:
            raise RuntimeError("no sampled visible token to emit")
        return row.last_token

    def retire(self, request_id):
        index = self.row_order.index(request_id)
        del self.rows[request_id]
        self.row_order.remove(request_id)
        if self.cache is None:
            return
        remaining = torch.tensor([i for i in range(len(self.row_order) + 1) if i != index], dtype=torch.long)
        if not self.row_order:
            self.cache = None
            self.cache_state = None
            self.next_logits = None
            return
        select_cache_rows(self.cache, remaining)
        self.cache_state.attention_mask = self.cache_state.attention_mask[remaining]
        self.cache_state.next_position = self.cache_state.next_position[remaining]
        self.cache_state.next_logits = self.cache_state.next_logits[remaining]
        self.next_logits = self.cache_state.next_logits

    def compact(self):
        if self.row_order:
            select_cache_rows(self.cache, torch.arange(len(self.row_order)))
        else:
            self.cache = None
            self.cache_state = None
            self.next_logits = None

    def decode_one(self, model, should_cancel=None) -> DecodeTrace:
        if len(self.row_order) != 1:
            raise ValueError("this pass decodes exactly one row")
        row = self.rows[self.row_order[0]]
        started = time.perf_counter()
        steps = []
        stop_reason = "max_new_tokens"
        try:
            if should_cancel is not None and should_cancel():
                stop_reason = "cancelled"
            else:
                self.prefill(model)
            if stop_reason != "cancelled":
                for sequence in range(row.request.max_output_tokens):
                    if should_cancel is not None and should_cancel():
                        stop_reason = "cancelled"
                        break
                    step_started = time.perf_counter()
                    self.step(model)
                    if self.sample() == "eos":
                        stop_reason = "eos"
                        break
                    step = TokenStep(token_id=self.emit(), sequence=sequence, elapsed_seconds=time.perf_counter() - step_started)
                    steps.append(step)
                    if self.on_emit is not None:
                        self.on_emit(step)
            return DecodeTrace(row.token_ids, steps, self.forward_count, stop_reason, self.prefill_seconds, None, time.perf_counter() - started)
        finally:
            self.retire(self.row_order[0])
            self.compact()
