"""A small GPT-style decoder used to exercise the cache end-to-end.

Weights are randomly initialised from a fixed seed. The point of this repo
is the *serving machinery* (paging, scheduling, batching), so a real-but-tiny
transformer is enough: the tests prove that generating with the paged KV
cache is bit-for-bit identical to cache-free recomputation.

The model offers two forward paths:

* :meth:`forward` — paged/batched, reads & writes the :class:`KVCachePool`
  through per-sequence block tables (what the engine uses), and
* :meth:`forward_dense` — a cache-free oracle over one full sequence.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .attention import dense_attention, paged_attention, write_kv_to_cache
from .config import ModelConfig
from .kv_cache import KVCachePool


@dataclass
class SeqForwardMeta:
    """Per-sequence metadata for one paged forward pass."""
    q_len: int                       # number of query tokens processed now
    context_len: int                 # total tokens after writing this step
    block_table: list[int]


def _layer_norm(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


class GPT:
    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        h = config.hidden_size
        kv_dim = config.num_kv_heads * config.head_dim
        rng = np.random.default_rng(config.seed)

        def randn(*shape, scale):
            return (rng.standard_normal(shape) * scale).astype(np.float32)

        s = 0.02
        self.wte = randn(config.vocab_size, h, scale=s)
        self.wpe = randn(config.max_position_embeddings, h, scale=s)
        self.layers = []
        for _ in range(config.num_layers):
            self.layers.append({
                "ln1_g": np.ones(h, np.float32), "ln1_b": np.zeros(h, np.float32),
                "Wq": randn(h, h, scale=s), "bq": np.zeros(h, np.float32),
                "Wk": randn(h, kv_dim, scale=s), "bk": np.zeros(kv_dim, np.float32),
                "Wv": randn(h, kv_dim, scale=s), "bv": np.zeros(kv_dim, np.float32),
                "Wo": randn(h, h, scale=s), "bo": np.zeros(h, np.float32),
                "ln2_g": np.ones(h, np.float32), "ln2_b": np.zeros(h, np.float32),
                "W1": randn(h, config.intermediate_size, scale=s),
                "b1": np.zeros(config.intermediate_size, np.float32),
                "W2": randn(config.intermediate_size, h, scale=s),
                "b2": np.zeros(h, np.float32),
            })
        self.lnf_g = np.ones(h, np.float32)
        self.lnf_b = np.zeros(h, np.float32)
        self.scale = 1.0 / np.sqrt(config.head_dim)

    # -- shape helpers --------------------------------------------------------
    def _split_heads(self, x: np.ndarray, num_heads: int) -> np.ndarray:
        return x.reshape(x.shape[0], num_heads, self.config.head_dim)

    # -- paged / batched forward ---------------------------------------------
    def forward(self, kv_cache: KVCachePool, input_ids: np.ndarray, positions: np.ndarray,
                slot_mapping: list[tuple[int, int]], seq_metas: list[SeqForwardMeta]) -> np.ndarray:
        """Run one step over a flat batch of tokens.

        Returns logits for the *last* token of each sequence,
        shape ``[num_seqs, vocab]`` (the only positions we sample from).
        """
        cfg = self.config
        hidden = self.wte[input_ids] + self.wpe[positions]   # [N, h]

        # Segment boundaries: token ranges that belong to each sequence.
        segments = []
        cursor = 0
        for meta in seq_metas:
            segments.append((cursor, cursor + meta.q_len))
            cursor += meta.q_len

        for layer_idx, p in enumerate(self.layers):
            normed = _layer_norm(hidden, p["ln1_g"], p["ln1_b"], cfg.layer_norm_eps)
            q = self._split_heads(normed @ p["Wq"] + p["bq"], cfg.num_heads)
            k = self._split_heads(normed @ p["Wk"] + p["bk"], cfg.num_kv_heads)
            v = self._split_heads(normed @ p["Wv"] + p["bv"], cfg.num_kv_heads)

            # Scatter this step's KV into the paged cache.
            write_kv_to_cache(kv_cache.key[layer_idx], kv_cache.value[layer_idx],
                              slot_mapping, k, v)

            attn_out = np.empty((hidden.shape[0], cfg.num_heads, cfg.head_dim), np.float32)
            for (lo, hi), meta in zip(segments, seq_metas):
                attn_out[lo:hi] = paged_attention(
                    q[lo:hi], kv_cache.key[layer_idx], kv_cache.value[layer_idx],
                    meta.block_table, meta.context_len, self.scale, cfg.num_queries_per_kv,
                )
            attn_flat = attn_out.reshape(hidden.shape[0], cfg.hidden_size)
            hidden = hidden + attn_flat @ p["Wo"] + p["bo"]

            normed2 = _layer_norm(hidden, p["ln2_g"], p["ln2_b"], cfg.layer_norm_eps)
            mlp = _gelu(normed2 @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]
            hidden = hidden + mlp

        hidden = _layer_norm(hidden, self.lnf_g, self.lnf_b, cfg.layer_norm_eps)
        last_idx = [hi - 1 for (_, hi) in segments]
        return hidden[last_idx] @ self.wte.T            # [num_seqs, vocab]

    # -- cache-free oracle ----------------------------------------------------
    def forward_dense(self, token_ids: list[int]) -> np.ndarray:
        """Full forward over one sequence; returns logits for every position."""
        cfg = self.config
        T = len(token_ids)
        positions = np.arange(T)
        hidden = self.wte[np.asarray(token_ids)] + self.wpe[positions]
        for p in self.layers:
            normed = _layer_norm(hidden, p["ln1_g"], p["ln1_b"], cfg.layer_norm_eps)
            q = self._split_heads(normed @ p["Wq"] + p["bq"], cfg.num_heads)
            k = self._split_heads(normed @ p["Wk"] + p["bk"], cfg.num_kv_heads)
            v = self._split_heads(normed @ p["Wv"] + p["bv"], cfg.num_kv_heads)
            attn = dense_attention(q, k, v, self.scale, cfg.num_queries_per_kv)
            hidden = hidden + attn.reshape(T, cfg.hidden_size) @ p["Wo"] + p["bo"]
            normed2 = _layer_norm(hidden, p["ln2_g"], p["ln2_b"], cfg.layer_norm_eps)
            mlp = _gelu(normed2 @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]
            hidden = hidden + mlp
        hidden = _layer_norm(hidden, self.lnf_g, self.lnf_b, cfg.layer_norm_eps)
        return hidden @ self.wte.T
