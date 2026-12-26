"""Pydantic contracts for the bounded single-request streaming API."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from egy_ticket_serving.config import get_settings


LabelModel = Literal["clf-v1", "prompt-v1"]


def _serving(name: str):
    return lambda: getattr(get_settings().serving, name)


class TriageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    text: str = Field(min_length=1)
    task: Literal["routing", "urgency"]
    adapter_id: Literal["base"] = "base"
    max_output_tokens: int = Field(default_factory=_serving("request_default_max_output_tokens"), ge=1)
    policy_version: Literal["1.0.0"] = "1.0.0"

    @field_validator("text")
    @classmethod
    def validate_ticket_text(cls, text: str) -> str:
        if not text.strip() or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", text):
            raise ValueError("text must contain visible content and no control characters")
        return text


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    runtime_version: Literal["1.0.0", "2.0.0"]
    policy_version: Literal["1.0.0"]
    # What labels a ticket. runtime-v1.yaml predates this field and means the version 1 prompt.
    label_model: LabelModel = "prompt-v1"
    max_input_characters: int = Field(default_factory=_serving("max_input_characters"), gt=0)
    max_output_tokens: int = Field(default_factory=_serving("max_output_tokens"), gt=0)
    queue_capacity: int = Field(default_factory=_serving("queue_capacity"), ge=1, le=32)
    event_queue_capacity: int = Field(default_factory=_serving("event_queue_capacity"), ge=1)
    event_queue_timeout_seconds: float = Field(default_factory=_serving("event_queue_timeout_seconds"), gt=0)
    deadline_seconds: float = Field(default_factory=_serving("deadline_seconds"), gt=0)
    heartbeat_seconds: float = Field(default_factory=_serving("heartbeat_seconds"), gt=0)
    active_slots: int = Field(ge=1, le=4)
    max_batch_rows: int = Field(default_factory=_serving("max_batch_size"), ge=1, le=32)
    batch_wait_ms: float = Field(default_factory=_serving("batch_wait_ms"), ge=0)
    max_batch_tokens: int = Field(default_factory=_serving("max_batch_tokens"), gt=0)
    max_prompt_tokens: int = Field(default_factory=_serving("max_prompt_tokens"), gt=0)
    prompt_candidate: Literal["zero_shot", "few_shot"] = "zero_shot"
    constrained_decoding: bool = False
    attn_implementation: Literal["eager"] = "eager"
    torch_num_threads: int = Field(gt=0, default=1)
    prompt_logging: Literal[False]
    initial_runtime_only: bool


ADMISSION_HTTP_STATUS = {
    "duplicate_request_id": 409,
    "queue_full": 429,
    "context_budget_exceeded": 429,
    "worker_stopped": 503,
    "prompt_too_long": 422,
    "invalid_request": 422,
}


class AdmissionError(ValueError):
    def __init__(self, code: Literal["duplicate_request_id", "queue_full", "worker_stopped", "prompt_too_long", "invalid_request", "context_budget_exceeded"], message: str):
        super().__init__(message)
        self.code = code

    @property
    def status_code(self) -> int:
        return ADMISSION_HTTP_STATUS.get(self.code, 500)


def check_request_limits(request: TriageRequest, max_input_characters: int, max_output_tokens: int) -> None:
    if len(request.text) > max_input_characters:
        raise AdmissionError("invalid_request", f"text exceeds {max_input_characters} characters")
    if request.max_output_tokens > max_output_tokens:
        raise AdmissionError("invalid_request", f"max_output_tokens exceeds {max_output_tokens}")


class StreamEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event: Literal["accepted", "prefill_started", "token", "completed", "cancelled", "error"]
    request_id: str
    sequence: int | None = None
    token_id: int | None = None
    text: str | None = None
    raw_text: str | None = None
    parsed: dict | None = None
    valid_json: bool | None = None
    generated_tokens: int | None = None
    stop_reason: str | None = None
    error_code: str | None = None
    message: str | None = None
    queue_seconds: float | None = None
    prefill_seconds: float | None = None
    ttft_seconds: float | None = None
    total_seconds: float | None = None
    prompt_tokens: int | None = None
    prompt_candidate: Literal["zero_shot", "few_shot"] | None = None
    prompt_sha256: str | None = None
    parser_version: str | None = None
    policy_version: str | None = None
    label_model: LabelModel | None = None


def encode_sse(event: StreamEvent) -> str:
    payload = event.model_dump_json(exclude_none=True)
    return f"event: {event.event}\ndata: {payload}\n\n"
