"""PyTorch/GPU backend for the PagedAttention engine.

Reuses the pure-Python scheduler and block-space manager from ``pagedattn`` and
runs the KV cache, attention kernel, and model forward in PyTorch on CPU or
CUDA. Install with ``pip install -e ".[gpu]"``.

    from pagedattn_gpu import TorchLLMEngine, GPTTorch
    from pagedattn import EngineConfig, SamplingParams
"""
from .attention_torch import dense_attention, paged_attention
from .engine_torch import TorchLLMEngine
from .kv_cache_torch import TorchKVCachePool
from .model_torch import GPTTorch, SeqForwardMeta
from .sampler_torch import sample

__all__ = [
    "TorchLLMEngine", "GPTTorch", "SeqForwardMeta", "TorchKVCachePool",
    "paged_attention", "dense_attention", "sample",
]
