"""Single source of pinned model identity, serving limits, and evaluation limits.

Every module that needs one of these values reads it through ``get_settings()`` at
use time, so ``override_settings`` (tests) changes behavior everywhere at once.
Checked-in YAML evidence configs keep their own copies because their bytes are
hash-pinned in published artifacts; loaders validate those copies against this
module instead of trusting them.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelSettings(_Frozen):
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    revision: str = Field(default="7ae557604adf67be50417f59c2c2f167def9a775", pattern=r"^[0-9a-f]{40}$")
    # Qwen2.5 chat end-of-turn (<|im_end|>) and end-of-text (<|endoftext|>).
    eos_token_ids: tuple[int, ...] = (151645, 151643)
    pad_token_id: int = 151643
    dtype: Literal["float32"] = "float32"
    device: Literal["cpu"] = "cpu"


class ServingSettings(_Frozen):
    """Production runtime values; RuntimeConfig defaults to these."""

    max_output_tokens: int = Field(default=24, gt=0)  # production cap per request
    max_prompt_tokens: int = Field(default=768, gt=0)
    max_input_characters: int = Field(default=500, gt=0)
    queue_capacity: int = Field(default=32, ge=1)
    event_queue_capacity: int = Field(default=32, ge=1)
    event_queue_timeout_seconds: float = Field(default=1.0, gt=0)
    deadline_seconds: float = Field(default=120.0, gt=0)
    heartbeat_seconds: float = Field(default=1.0, gt=0)
    max_batch_tokens: int = Field(default=2048, gt=0)  # 8 x (218 longest zero-shot prompt + 24) = 1936, rounded up to 256s
    request_body_max_bytes: int = Field(default=8192, gt=0)
    api_key_min_characters: int = Field(default=32, ge=1)  # nothing limits guesses, so a short key is refused at startup
    # P3 static batching, shipped on: up to 8 admitted requests decode together, one row each,
    # in a single forward per step. 1 would restore the one-request-at-a-time scheduler.
    max_batch_size: int = Field(default=8, ge=1, le=32)
    batch_wait_ms: float = Field(default=10.0, ge=0)  # how long the worker waits to fill a batch

    @property
    def request_default_max_output_tokens(self) -> int:
        """Budget for a request that omits max_output_tokens: always the production cap.

        Derived rather than stored so it cannot drift above the cap and turn an
        omitted field into a rejected request.
        """
        return self.max_output_tokens


class WorkerDefaults(_Frozen):
    """Values a GenerationWorker uses when built without a RuntimeConfig (tests, tools)."""

    queue_capacity: int = Field(default=32, ge=1)
    max_prompt_tokens: int = Field(default=768, gt=0)
    max_input_characters: int = Field(default=500, gt=0)
    max_output_tokens: int = Field(default=64, gt=0)
    prompt_candidate: Literal["zero_shot", "few_shot"] = "zero_shot"
    event_queue_capacity: int = Field(default=32, ge=1)
    event_queue_timeout_seconds: float = Field(default=1.0, gt=0)
    deadline_seconds: float = Field(default=120.0, gt=0)
    heartbeat_seconds: float = Field(default=1.0, gt=0)
    max_batch_rows: int = Field(default=1, ge=1)
    batch_wait_ms: float = Field(default=10.0, ge=0)


class EvaluationSettings(_Frozen):
    max_prompt_tokens: int = Field(default=768, gt=0)
    max_input_characters: int = Field(default=500, gt=0)
    cache_experiment_max_prompt_tokens: int = Field(default=256, gt=0)
    generation_parity_max_new_tokens: int = Field(default=64, gt=0)  # upper bound for parity configs
    prompt_baseline_max_new_tokens: int = Field(default=96, gt=0)  # unconstrained prompt comparison
    seed: int = 42


class AssistantSettings(_Frozen):
    """Limits of the store assistant for the draft of a model writer."""

    max_reply_characters: int = Field(default=600, gt=0)  # the longest template reply has 395
    max_summary_characters: int = Field(default=250, gt=0)  # the longest template summary has 148. Also for missing information.
    min_arabic_share: float = Field(default=0.5, gt=0, le=1)  # of all letters, so Latin product names are fine
    max_named_words: int = Field(default=5, gt=0)  # so the reasons stay short when a draft is full of invented numbers
    max_writer_tokens: int = Field(default=768, gt=0)  # a whole draft. A longer one is cut off, and the template reply is shown.
    writer_seconds: float = Field(default=30.0, gt=0)  # how long the support agent waits. No model has been measured yet.


class Settings(_Frozen):
    model: ModelSettings = ModelSettings()
    serving: ServingSettings = ServingSettings()
    worker: WorkerDefaults = WorkerDefaults()
    evaluation: EvaluationSettings = EvaluationSettings()
    # Left out of every dump, so these limits never change the hash that /v1/versions reports for the triage server.
    assistant: AssistantSettings = Field(default=AssistantSettings(), exclude=True)

    @property
    def constrained_max_new_tokens(self) -> int:
        """Constrained generation always uses the production cap."""
        return self.serving.max_output_tokens

    def canonical_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def sha256(self) -> str:
        return sha256(self.canonical_json().encode("utf-8")).hexdigest()


_settings = Settings()


def get_settings() -> Settings:
    return _settings


def _updated(previous: Settings, sections: dict) -> Settings:
    updates = {}
    for name, changes in sections.items():
        current = getattr(previous, name)
        updates[name] = type(current).model_validate(current.model_dump() | changes)
    return previous.model_copy(update=updates)


def replace_settings(**sections: dict) -> Settings:
    """Permanently change settings for this process (CLI flags only, before loading)."""
    global _settings
    _settings = _updated(_settings, sections)
    return _settings


@contextmanager
def override_settings(**sections: dict) -> Iterator[Settings]:
    """Temporarily replace fields, e.g. ``override_settings(model={"eos_token_ids": (7,)})``."""
    global _settings
    previous = _settings
    _settings = _updated(previous, sections)
    try:
        yield _settings
    finally:
        _settings = previous


def validate_pinned_fields(config, expected: dict) -> None:
    """Fail when a loaded YAML config disagrees with this module (replaces Literal pins)."""
    for name, value in expected.items():
        actual = getattr(config, name)
        if (list(actual) if isinstance(actual, (list, tuple)) else actual) != value:
            raise ValueError(f"{name}={actual!r} does not match config module value {value!r}")
