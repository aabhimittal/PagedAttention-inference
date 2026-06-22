"""Configuration objects for the PagedAttention engine.

These mirror the configuration surface of a production LLM serving system
(model shape, KV-cache paging, and scheduler limits) but are intentionally
small and dependency-free so the whole engine runs on a CPU in CI.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """Shape of the decoder-only transformer.

    ``num_kv_heads`` may be smaller than ``num_heads`` to enable
    grouped-query attention (GQA), the layout used by most modern
    production models (Llama-3, Mistral, ...).
    """

    vocab_size: int = 256
    hidden_size: int = 128
    num_layers: int = 4
    num_heads: int = 8
    num_kv_heads: int | None = None
    intermediate_size: int | None = None
    max_position_embeddings: int = 2048
    layer_norm_eps: float = 1e-5
    seed: int = 0

    def __post_init__(self) -> None:
        if self.num_kv_heads is None:
            self.num_kv_heads = self.num_heads
        if self.intermediate_size is None:
            self.intermediate_size = 4 * self.hidden_size
        assert self.hidden_size % self.num_heads == 0, "hidden_size must divide num_heads"
        assert self.num_heads % self.num_kv_heads == 0, "num_heads must be a multiple of num_kv_heads"

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def num_queries_per_kv(self) -> int:
        return self.num_heads // self.num_kv_heads


@dataclass
class CacheConfig:
    """Paging parameters for the KV cache.

    ``num_gpu_blocks`` is the size of the fast tier (the analogue of GPU
    HBM), ``num_cpu_blocks`` the size of the swap tier (the analogue of
    host RAM used by vLLM for preemption-by-swapping).
    """

    block_size: int = 16
    num_gpu_blocks: int = 256
    num_cpu_blocks: int = 256
    enable_prefix_caching: bool = True


@dataclass
class SchedulerConfig:
    """Admission-control limits for continuous batching."""

    max_num_seqs: int = 256
    max_num_batched_tokens: int = 2048
    # "recompute" (drop KV, re-prefill later) or "swap" (move KV to CPU tier)
    preemption_mode: str = "recompute"


@dataclass
class EngineConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
