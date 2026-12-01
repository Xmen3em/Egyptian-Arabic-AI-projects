"""Local KV-cache tensor-shape, mutation, and matched-timing experiments."""

from contextlib import contextmanager
from pathlib import Path
import time
from typing import Literal

import torch
import yaml

from evaluation.check_generation_parity import GenerationParityConfig


class CacheExperimentConfig(GenerationParityConfig):
    trust_remote_code: Literal[False]
    repetitions: Literal[5]
    warmups_per_path: Literal[1]
    lengths: Literal[[20, 200]]
    mutation: Literal["physical_mask_length"]

    def parity_case(self):
        selected = [case for case in self.cases if case.id == "parity_billing"]
        if len(selected) != 1:
            raise ValueError("one parity_billing case is required")
        return selected[0]


def load_experiment_config(path: Path) -> CacheExperimentConfig:
    return CacheExperimentConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


@contextmanager
def trace_model_calls(model):
    """Observe actual model invocations; forward count alone cannot show tensor work."""
    forward_shapes = []
    original_forward = model.forward

    def traced_forward(*args, **kwargs):
        started = time.perf_counter()
        try:
            return original_forward(*args, **kwargs)
        finally:
            input_ids = kwargs["input_ids"]
            attention_mask = kwargs["attention_mask"]
            position_ids = kwargs["position_ids"]
            forward_shapes.append({
                "call_index": len(forward_shapes),
                "input_shape": list(input_ids.shape),
                "mask_shape": list(attention_mask.shape),
                "position_ids": position_ids.tolist(),
                "use_cache": kwargs["use_cache"],
                "elapsed_seconds": time.perf_counter() - started,
            })

    model.forward = traced_forward
    try:
        yield forward_shapes
    finally:
        model.forward = original_forward


def make_length_fixture(length: int) -> tuple[torch.Tensor, torch.Tensor]:
    if length not in (20, 200):
        raise ValueError("timing fixtures are fixed at 20 or 200 tokens")
    input_ids = torch.arange(length, dtype=torch.long).remainder(100).unsqueeze(0)
    return input_ids, torch.ones_like(input_ids)
