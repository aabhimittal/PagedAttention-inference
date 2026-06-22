"""Physical and logical block abstractions.

A *block* is a fixed-size slot that stores the key/value vectors for
``block_size`` consecutive tokens. PagedAttention's central idea is that a
sequence's KV cache need not be physically contiguous: it is a *list* of
physical blocks (a "block table"), exactly like virtual memory pages mapped
to physical frames.
"""
from __future__ import annotations

from enum import Enum


class Device(Enum):
    GPU = "gpu"
    CPU = "cpu"


class PhysicalTokenBlock:
    """A physical slot in a KV-cache pool.

    ``ref_count`` tracks how many sequences currently map this physical
    block. A ref-count above one means the block is *shared* (e.g. a common
    prompt prefix across a beam or across requests) and must be copied
    before an in-place write — copy-on-write.
    """

    __slots__ = ("device", "block_number", "block_size", "ref_count", "block_hash", "num_hashed_tokens")

    def __init__(self, device: Device, block_number: int, block_size: int) -> None:
        self.device = device
        self.block_number = block_number
        self.block_size = block_size
        self.ref_count = 0
        # Prefix-cache bookkeeping (content hash of the tokens stored here).
        self.block_hash: int | None = None
        self.num_hashed_tokens = 0

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"PhysicalTokenBlock(device={self.device.value}, "
            f"number={self.block_number}, ref_count={self.ref_count})"
        )


class LogicalTokenBlock:
    """A sequence-local view of one block's worth of token ids.

    Logical blocks let a sequence reason about its tokens in fixed-size
    pages without knowing which physical block backs each page.
    """

    __slots__ = ("block_number", "block_size", "token_ids", "num_tokens")

    def __init__(self, block_number: int, block_size: int) -> None:
        self.block_number = block_number
        self.block_size = block_size
        self.token_ids: list[int] = []
        self.num_tokens = 0

    def is_empty(self) -> bool:
        return self.num_tokens == 0

    def is_full(self) -> bool:
        return self.num_tokens == self.block_size

    def num_empty_slots(self) -> int:
        return self.block_size - self.num_tokens

    def append_tokens(self, token_ids: list[int]) -> None:
        assert len(token_ids) <= self.num_empty_slots()
        self.token_ids.extend(token_ids)
        self.num_tokens += len(token_ids)

    def get_token_ids(self) -> list[int]:
        return self.token_ids
