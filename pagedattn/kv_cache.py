"""Physical KV-cache storage: flat pools of fixed-size blocks.

Layout per layer: ``[num_blocks, block_size, num_kv_heads, head_dim]`` for
keys and (separately) values. A sequence reads/writes these arrays only
through its block table, so its KV need never be contiguous.
"""
from __future__ import annotations

import numpy as np


class KVCachePool:
    def __init__(self, num_layers: int, num_blocks: int, block_size: int,
                 num_kv_heads: int, head_dim: int, dtype=np.float32) -> None:
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        shape = (num_blocks, block_size, num_kv_heads, head_dim)
        self.key = [np.zeros(shape, dtype=dtype) for _ in range(num_layers)]
        self.value = [np.zeros(shape, dtype=dtype) for _ in range(num_layers)]

    def copy_block(self, src_bn: int, dst_bn: int) -> None:
        """Copy-on-write within this pool (used when a shared block forks)."""
        for layer in range(self.num_layers):
            self.key[layer][dst_bn] = self.key[layer][src_bn]
            self.value[layer][dst_bn] = self.value[layer][src_bn]

    def swap_to(self, other: "KVCachePool", mapping: dict[int, int]) -> None:
        """Copy blocks from this pool into ``other`` per ``{src_bn: dst_bn}``."""
        for src_bn, dst_bn in mapping.items():
            for layer in range(self.num_layers):
                other.key[layer][dst_bn] = self.key[layer][src_bn]
                other.value[layer][dst_bn] = self.value[layer][src_bn]
