"""Token sampling from logits."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SamplingParams:
    temperature: float = 0.0     # 0 -> greedy (argmax)
    top_k: int = 0               # 0 -> disabled
    top_p: float = 1.0
    max_tokens: int = 64
    seed: int | None = None
    stop_token_ids: tuple[int, ...] = ()


def sample(logits: np.ndarray, params: SamplingParams, rng: np.random.Generator) -> int:
    if params.temperature <= 0.0:
        return int(np.argmax(logits))

    logits = logits.astype(np.float64) / params.temperature
    if params.top_k and params.top_k < logits.shape[-1]:
        kth = np.partition(logits, -params.top_k)[-params.top_k]
        logits = np.where(logits < kth, -np.inf, logits)

    probs = np.exp(logits - np.max(logits))
    probs /= probs.sum()

    if params.top_p < 1.0:
        order = np.argsort(probs)[::-1]
        cdf = np.cumsum(probs[order])
        cutoff = np.searchsorted(cdf, params.top_p) + 1
        keep = order[:cutoff]
        mask = np.zeros_like(probs, dtype=bool)
        mask[keep] = True
        probs = np.where(mask, probs, 0.0)
        probs /= probs.sum()

    return int(rng.choice(len(probs), p=probs))
