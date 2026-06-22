"""The PagedAttention kernel (NumPy reference) and a dense oracle.

``paged_attention`` reads keys/values from non-contiguous physical blocks
via a block table and produces exactly the same result as ``dense_attention``
applied to the gathered, contiguous tensors. The end-to-end tests rely on
that equivalence.
"""
from __future__ import annotations

import numpy as np


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def write_kv_to_cache(key_cache: np.ndarray, value_cache: np.ndarray,
                      slot_mapping: list[tuple[int, int]],
                      keys: np.ndarray, values: np.ndarray) -> None:
    """Scatter new token KV into the paged cache.

    ``slot_mapping[i] = (block_number, offset)`` is the physical slot for the
    i-th new token. ``keys``/``values`` have shape ``[num_new, num_kv_heads,
    head_dim]``. This is the moral equivalent of vLLM's ``reshape_and_cache``.
    """
    for i, (block_number, offset) in enumerate(slot_mapping):
        key_cache[block_number, offset] = keys[i]
        value_cache[block_number, offset] = values[i]


def gather_kv(key_cache: np.ndarray, value_cache: np.ndarray,
              block_table: list[int], context_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Gather the first ``context_len`` tokens' KV from paged blocks."""
    block_size = key_cache.shape[1]
    ks, vs = [], []
    remaining = context_len
    for bn in block_table:
        if remaining <= 0:
            break
        take = min(block_size, remaining)
        ks.append(key_cache[bn, :take])
        vs.append(value_cache[bn, :take])
        remaining -= take
    keys = np.concatenate(ks, axis=0)
    values = np.concatenate(vs, axis=0)
    return keys, values


def _expand_kv_heads(x: np.ndarray, num_queries_per_kv: int) -> np.ndarray:
    """Repeat KV heads for grouped-query attention -> [T, num_q_heads, d]."""
    if num_queries_per_kv == 1:
        return x
    return np.repeat(x, num_queries_per_kv, axis=1)


def paged_attention(query: np.ndarray, key_cache: np.ndarray, value_cache: np.ndarray,
                    block_table: list[int], context_len: int, scale: float,
                    num_queries_per_kv: int = 1) -> np.ndarray:
    """Causal attention for the tail ``query`` tokens of one sequence.

    ``query`` has shape ``[q_len, num_q_heads, head_dim]`` and corresponds to
    the last ``q_len`` positions of the sequence (positions
    ``context_len - q_len .. context_len - 1``). Returns the attention output
    with the same shape.
    """
    q_len, num_q_heads, head_dim = query.shape
    keys, values = gather_kv(key_cache, value_cache, block_table, context_len)
    keys = _expand_kv_heads(keys, num_queries_per_kv)      # [ctx, num_q_heads, d]
    values = _expand_kv_heads(values, num_queries_per_kv)

    # scores[q, h, k] = (query[q,h] . keys[k,h]) * scale
    scores = np.einsum("qhd,khd->qhk", query, keys) * scale

    # Causal mask: query position p = (context_len - q_len) + q attends to k <= p.
    start = context_len - q_len
    q_pos = start + np.arange(q_len)[:, None]      # [q_len, 1]
    k_pos = np.arange(context_len)[None, :]        # [1, ctx]
    mask = k_pos > q_pos                            # [q_len, ctx]
    scores = np.where(mask[:, None, :], -np.inf, scores)

    weights = _softmax(scores, axis=-1)            # [q_len, num_q_heads, ctx]
    out = np.einsum("qhk,khd->qhd", weights, values)
    return out


def dense_attention(query: np.ndarray, key: np.ndarray, value: np.ndarray,
                    scale: float, num_queries_per_kv: int = 1) -> np.ndarray:
    """Cache-free causal attention oracle over contiguous tensors.

    All of ``query``/``key``/``value`` cover the same ``T`` positions;
    ``key``/``value`` carry ``num_kv_heads`` heads (expanded for GQA).
    """
    T = query.shape[0]
    key = _expand_kv_heads(key, num_queries_per_kv)
    value = _expand_kv_heads(value, num_queries_per_kv)
    scores = np.einsum("qhd,khd->qhk", query, key) * scale
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    scores = np.where(mask[:, None, :], -np.inf, scores)
    weights = _softmax(scores, axis=-1)
    return np.einsum("qhk,khd->qhd", weights, value)
