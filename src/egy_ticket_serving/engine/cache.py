"""Version-pinned public cache operations for one request."""

from dataclasses import dataclass

import torch
from transformers.cache_utils import DynamicCache


@dataclass
class CacheState:
    cache: DynamicCache
    attention_mask: torch.Tensor
    next_position: torch.Tensor
    next_logits: torch.Tensor


def new_cache(model) -> DynamicCache:
    return DynamicCache(config=model.config)


def select_cache_rows(cache: DynamicCache, indices: torch.Tensor) -> None:
    cache.batch_select_indices(indices)
