"""PagedAttention kernel and dense oracle, PyTorch edition.

A near line-for-line port of ``pagedattn/attention.py`` that runs on whatever
device the tensors live on (CPU here in CI, CUDA on Colab/Kaggle/Modal). It is
a *reference* kernel — clear and correct, per-sequence — not a fused CUDA
kernel; the point is that the paging/serving stack runs on a real GPU.
"""
from __future__ import annotations

import torch


def write_kv_to_cache(key_cache: torch.Tensor, value_cache: torch.Tensor,
                      slot_mapping: list[tuple[int, int]],
                      keys: torch.Tensor, values: torch.Tensor) -> None:
    """Scatter new-token KV into the paged cache (vLLM's reshape_and_cache)."""
    if not slot_mapping:
        return
    block_idx = torch.tensor([b for b, _ in slot_mapping], device=key_cache.device, dtype=torch.long)
    offsets = torch.tensor([o for _, o in slot_mapping], device=key_cache.device, dtype=torch.long)
    key_cache[block_idx, offsets] = keys.to(key_cache.dtype)
    value_cache[block_idx, offsets] = values.to(value_cache.dtype)


def gather_kv(key_cache: torch.Tensor, value_cache: torch.Tensor,
              block_table: list[int], context_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather the first ``context_len`` tokens' KV from paged blocks."""
    block_size = key_cache.shape[1]
    num_blocks = (context_len + block_size - 1) // block_size
    idx = torch.tensor(block_table[:num_blocks], device=key_cache.device, dtype=torch.long)
    keys = key_cache[idx].reshape(-1, key_cache.shape[2], key_cache.shape[3])[:context_len]
    values = value_cache[idx].reshape(-1, value_cache.shape[2], value_cache.shape[3])[:context_len]
    return keys, values


def _expand_kv_heads(x: torch.Tensor, num_queries_per_kv: int) -> torch.Tensor:
    if num_queries_per_kv == 1:
        return x
    return x.repeat_interleave(num_queries_per_kv, dim=1)


def paged_attention(query: torch.Tensor, key_cache: torch.Tensor, value_cache: torch.Tensor,
                    block_table: list[int], context_len: int, scale: float,
                    num_queries_per_kv: int = 1) -> torch.Tensor:
    """Causal attention for the tail ``query`` tokens of one sequence.

    ``query``: ``[q_len, num_q_heads, head_dim]`` for positions
    ``context_len - q_len .. context_len - 1``. Returns the same shape.
    """
    q_len = query.shape[0]
    keys, values = gather_kv(key_cache, value_cache, block_table, context_len)
    keys = _expand_kv_heads(keys, num_queries_per_kv)      # [ctx, H, D]
    values = _expand_kv_heads(values, num_queries_per_kv)

    scores = torch.einsum("qhd,khd->qhk", query, keys.to(query.dtype)) * scale
    start = context_len - q_len
    q_pos = start + torch.arange(q_len, device=query.device).unsqueeze(1)
    k_pos = torch.arange(context_len, device=query.device).unsqueeze(0)
    mask = (k_pos > q_pos).unsqueeze(1)                    # [q_len, 1, ctx]
    scores = scores.masked_fill(mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return torch.einsum("qhk,khd->qhd", weights, values.to(query.dtype))


def dense_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                    scale: float, num_queries_per_kv: int = 1) -> torch.Tensor:
    """Cache-free causal attention oracle over contiguous tensors."""
    T = query.shape[0]
    key = _expand_kv_heads(key, num_queries_per_kv)
    value = _expand_kv_heads(value, num_queries_per_kv)
    scores = torch.einsum("qhd,khd->qhk", query, key) * scale
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=query.device), diagonal=1)
    scores = scores.masked_fill(mask.unsqueeze(1), float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return torch.einsum("qhk,khd->qhd", weights, value)
