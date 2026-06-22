"""Reference-counted physical block pool with copy-on-write support."""
from __future__ import annotations

from .block import Device, PhysicalTokenBlock


class OutOfMemoryError(RuntimeError):
    """Raised when no free physical block is available."""


class BlockAllocator:
    """Manages a flat pool of ``num_blocks`` physical blocks.

    This is the moral equivalent of a page-frame allocator. Sharing is
    modelled with reference counts so that copy-on-write (used for prefix
    sharing and beam search forking) is exact.
    """

    def __init__(self, device: Device, block_size: int, num_blocks: int) -> None:
        self.device = device
        self.block_size = block_size
        self.num_blocks = num_blocks
        self._all_blocks = [PhysicalTokenBlock(device, i, block_size) for i in range(num_blocks)]
        # Free list as a stack for O(1) alloc/free and deterministic reuse.
        self._free: list[PhysicalTokenBlock] = list(reversed(self._all_blocks))

    def allocate(self) -> PhysicalTokenBlock:
        if not self._free:
            raise OutOfMemoryError(
                f"{self.device.value} block pool exhausted ({self.num_blocks} blocks)"
            )
        block = self._free.pop()
        assert block.ref_count == 0
        block.ref_count = 1
        block.block_hash = None
        block.num_hashed_tokens = 0
        return block

    def fork(self, block: PhysicalTokenBlock) -> PhysicalTokenBlock:
        """Share an existing block: bump its ref count and return it."""
        assert block.ref_count > 0
        block.ref_count += 1
        return block

    def free(self, block: PhysicalTokenBlock) -> None:
        if block.ref_count == 0:
            raise ValueError(f"double free of block {block.block_number}")
        block.ref_count -= 1
        if block.ref_count == 0:
            self._free.append(block)

    def get_num_free_blocks(self) -> int:
        return len(self._free)

    def get_num_total_blocks(self) -> int:
        return self.num_blocks
