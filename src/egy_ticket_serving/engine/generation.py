"""Full-context greedy decoding oracle with explicit EOS and token budgets."""

from dataclasses import dataclass
import time

from pydantic import BaseModel, ConfigDict, Field
import torch

from egy_ticket_serving.config import get_settings


class DecodeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_new_tokens: int = Field(default_factory=lambda: get_settings().worker.max_output_tokens, ge=1)
    eos_token_ids: tuple[int, ...] = Field(default_factory=lambda: get_settings().model.eos_token_ids)
    pad_token_id: int = Field(default_factory=lambda: get_settings().model.pad_token_id)
    logits_atol: float = Field(default=0.0001, gt=0)
    logits_rtol: float = Field(default=0.0001, ge=0)


class TokenStep(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    token_id: int
    sequence: int
    elapsed_seconds: float
    logits: torch.Tensor | None = None


@dataclass
class DecodeTrace:
    token_ids: list[int]
    steps: list[TokenStep]
    forward_count: int
    stop_reason: str
    prefill_seconds: float | None
    ttft_seconds: float | None
    total_decode_seconds: float


def validate_inputs(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> None:
    if input_ids.ndim != 2 or attention_mask.ndim != 2:
        raise ValueError("input_ids and attention_mask must be rank-2 tensors")
    if input_ids.shape != attention_mask.shape:
        raise ValueError("attention_mask must match input_ids shape")
    if input_ids.shape[1] == 0:
        raise ValueError("prompt must contain at least one token")
    if not torch.all((attention_mask == 0) | (attention_mask == 1)):
        raise ValueError("attention_mask must contain only 0 or 1")
    if not torch.all(attention_mask.sum(dim=-1) > 0):
        raise ValueError("each row must contain at least one real token")


def decode_full_context(
    model, input_ids: torch.Tensor, attention_mask: torch.Tensor, config: DecodeConfig
) -> DecodeTrace:
    if input_ids.shape[0] != 1:
        raise ValueError("P2 full-context decoder accepts one request at a time")
    validate_inputs(input_ids, attention_mask)
    current_ids = input_ids
    current_mask = attention_mask
    tokens = []
    steps = []
    forward_count = 0
    stop_reason = "max_new_tokens"
    decode_started = time.perf_counter()
    prefill_seconds = None
    ttft_seconds = None
    with torch.inference_mode():
        for sequence in range(config.max_new_tokens):
            started = time.perf_counter()
            position_ids = (current_mask.long().cumsum(-1) - 1).clamp_min(0)
            outputs = model(
                input_ids=current_ids, attention_mask=current_mask,
                position_ids=position_ids, use_cache=False, logits_to_keep=1,
            )
            forward_count += 1
            if sequence == 0:
                prefill_seconds = time.perf_counter() - started
            last_positions = current_mask.sum(dim=-1) - 1
            if outputs.logits.shape[1] == 1:
                next_logits = outputs.logits[:, -1]
            else:
                next_logits = outputs.logits[torch.arange(current_ids.shape[0]), last_positions]
            next_token = int(next_logits[0].argmax(dim=-1).item())
            if next_token in config.eos_token_ids:
                stop_reason = "eos"
                break
            tokens.append(next_token)
            steps.append(TokenStep(
                token_id=next_token, sequence=sequence,
                elapsed_seconds=time.perf_counter() - started,
                logits=next_logits[0].detach().cpu().clone(),
            ))
            if sequence == 0:
                ttft_seconds = time.perf_counter() - decode_started
            current_ids = torch.cat([current_ids, torch.tensor([[next_token]], dtype=current_ids.dtype)], dim=1)
            current_mask = torch.cat([current_mask, torch.ones((current_mask.shape[0], 1), dtype=current_mask.dtype)], dim=1)
    return DecodeTrace(
        tokens, steps, forward_count, stop_reason, prefill_seconds, ttft_seconds,
        time.perf_counter() - decode_started,
    )
