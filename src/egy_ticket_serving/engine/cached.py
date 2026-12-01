"""Single-request KV prefill and one-token greedy decode."""

from collections.abc import Callable
import time

import torch

from egy_ticket_serving.engine.cache import CacheState, new_cache
from egy_ticket_serving.engine.generation import DecodeConfig, DecodeTrace, TokenStep, validate_inputs


def prefill(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, with_timing: bool = False):
    validate_inputs(input_ids, attention_mask)
    cache = new_cache(model)
    position_ids = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)
    with torch.inference_mode():
        forward_started = time.perf_counter()
        outputs = model(
            input_ids=input_ids, attention_mask=attention_mask,
            position_ids=position_ids, cache=cache, use_cache=True, logits_to_keep=1,
        )
        prefill_seconds = time.perf_counter() - forward_started
    state = CacheState(outputs.cache, attention_mask.clone(), attention_mask.sum(dim=-1) - 1, outputs.logits[:, -1])
    return (state, prefill_seconds) if with_timing else state


def forward_next_token(model, state: CacheState, token_id: int) -> torch.Tensor:
    next_input = torch.tensor([[token_id]], dtype=state.attention_mask.dtype)
    state.attention_mask = torch.cat([
        state.attention_mask, torch.ones((state.attention_mask.shape[0], 1), dtype=state.attention_mask.dtype),
    ], dim=1)
    state.next_position = state.attention_mask.sum(dim=-1) - 1
    with torch.inference_mode():
        outputs = model(
            input_ids=next_input, attention_mask=state.attention_mask,
            position_ids=state.next_position.unsqueeze(-1), cache=state.cache,
            use_cache=True, logits_to_keep=1,
        )
    state.cache = outputs.cache
    return outputs.logits[:, -1]


def forward_batch_tokens(model, state: CacheState, token_ids: torch.Tensor) -> torch.Tensor:
    """Feed one token per row (stopped rows feed pad, which later rows never read)."""
    next_input = token_ids.reshape(-1, 1).to(state.attention_mask.dtype)
    state.attention_mask = torch.cat([
        state.attention_mask, torch.ones((state.attention_mask.shape[0], 1), dtype=state.attention_mask.dtype),
    ], dim=1)
    state.next_position = state.attention_mask.sum(dim=-1) - 1
    with torch.inference_mode():
        outputs = model(
            input_ids=next_input, attention_mask=state.attention_mask,
            position_ids=state.next_position.unsqueeze(-1), cache=state.cache,
            use_cache=True, logits_to_keep=1,
        )
    state.cache = outputs.cache
    return outputs.logits[:, -1]


def decode_cached(
    model, input_ids: torch.Tensor, attention_mask: torch.Tensor, config: DecodeConfig,
    on_token: Callable[[TokenStep], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    logits_processor: Callable | None = None,
    collect_logits: bool = False,
) -> DecodeTrace:
    if input_ids.shape[0] != 1:
        raise ValueError("P2 cached decoder accepts one request at a time")
    if should_cancel is not None and should_cancel():
        return DecodeTrace([], [], 0, "cancelled", None, None, 0.0)
    decode_started = time.perf_counter()
    tokens = []
    steps = []
    stop_reason = "max_new_tokens"
    forward_count = 1
    ttft_seconds = None
    with torch.inference_mode():
        state, prefill_seconds = prefill(model, input_ids, attention_mask, with_timing=True)
        for sequence in range(config.max_new_tokens):
            if should_cancel is not None and should_cancel():
                stop_reason = "cancelled"
                break
            started = time.perf_counter()
            if sequence == 0:
                logits = state.next_logits
                elapsed_seconds = time.perf_counter() - decode_started
                ttft_seconds = elapsed_seconds
            else:
                logits = forward_next_token(model, state, tokens[-1])
                forward_count += 1
                elapsed_seconds = time.perf_counter() - started
            if logits_processor is not None:
                current_ids = torch.cat([input_ids, torch.tensor([tokens], dtype=input_ids.dtype)], dim=1)
                logits = logits_processor(current_ids, logits)
            next_token = int(logits[0].argmax(dim=-1).item())
            if next_token in config.eos_token_ids:
                stop_reason = "eos"
                break
            tokens.append(next_token)
            steps.append(TokenStep(
                token_id=next_token, sequence=sequence,
                elapsed_seconds=elapsed_seconds,
                logits=logits[0].detach().cpu().clone() if collect_logits else None,
            ))
            if on_token is not None:
                on_token(steps[-1])
    return DecodeTrace(
        tokens, steps, forward_count, stop_reason, prefill_seconds, ttft_seconds,
        time.perf_counter() - decode_started,
    )
