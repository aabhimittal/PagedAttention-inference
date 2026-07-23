"""Physical KV-cache storage as device tensors (CPU or CUDA)."""
from __future__ import annotations

import torch


class TorchKVCachePool:
    def __init__(self, num_layers: int, num_blocks: int, block_size: int,
                 num_kv_heads: int, head_dim: int, device: str = "cpu",
                 dtype: torch.dtype = torch.float32) -> None:
        self.num_layers = num_layers
        self.device = device
        shape = (num_blocks, block_size, num_kv_heads, head_dim)
        self.key = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(num_layers)]
        self.value = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(num_layers)]

    def copy_block(self, src_bn: int, dst_bn: int) -> None:
        for layer in range(self.num_layers):
            self.key[layer][dst_bn] = self.key[layer][src_bn]
            self.value[layer][dst_bn] = self.value[layer][src_bn]

    def swap_to(self, other: "TorchKVCachePool", mapping: dict[int, int]) -> None:
        for src_bn, dst_bn in mapping.items():
            for layer in range(self.num_layers):
                other.key[layer][dst_bn] = self.key[layer][src_bn].to(other.key[layer].device)
                other.value[layer][dst_bn] = self.value[layer][src_bn].to(other.value[layer].device)
