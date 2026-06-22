"""Maps logical sequence blocks to physical KV-cache blocks.

This is the heart of PagedAttention: it gives each sequence a *block table*
(a list of physical block numbers) instead of a single contiguous KV region.
It supports:

* on-demand block allocation as a sequence grows,
* copy-on-write for shared prefixes / forked sequences,
* automatic prefix caching (content-hashed prompt blocks), and
* preemption by swapping blocks to a slower CPU tier.
"""
from __future__ import annotations

from .block import Device, PhysicalTokenBlock
from .block_allocator import BlockAllocator
from .config import CacheConfig
from .sequence import Sequence, SequenceGroup, SequenceStatus


class AllocStatus:
    OK = "ok"
    LATER = "later"      # fits eventually, not right now
    NEVER = "never"      # cannot ever fit, even on an empty cache


class BlockSpaceManager:
    def __init__(self, cache_config: CacheConfig) -> None:
        self.block_size = cache_config.block_size
        self.enable_prefix_caching = cache_config.enable_prefix_caching
        self.gpu_allocator = BlockAllocator(Device.GPU, self.block_size, cache_config.num_gpu_blocks)
        self.cpu_allocator = BlockAllocator(Device.CPU, self.block_size, cache_config.num_cpu_blocks)
        # seq_id -> list of physical blocks (its block table)
        self.block_tables: dict[int, list[PhysicalTokenBlock]] = {}
        # content hash -> physical block (only fully-computed GPU blocks)
        self.cached_blocks: dict[int, PhysicalTokenBlock] = {}

    # -- prefix-cache hashing -------------------------------------------------
    def _hash_block(self, token_ids: list[int], logical_index: int) -> int:
        end = (logical_index + 1) * self.block_size
        # Hash the whole prefix so that two blocks collide only if every
        # preceding token (and thus the KV they produce) is identical.
        return hash(tuple(token_ids[:end]))

    # -- admission ------------------------------------------------------------
    def can_allocate(self, seq_group: SequenceGroup) -> str:
        seq = seq_group.get_seqs(SequenceStatus.WAITING)[0]
        num_required = seq.num_logical_blocks()
        if num_required > self.gpu_allocator.get_num_total_blocks():
            return AllocStatus.NEVER
        # Conservative: prefix-cache hits may reduce this, but never increase it.
        if self.gpu_allocator.get_num_free_blocks() >= num_required:
            return AllocStatus.OK
        return AllocStatus.LATER

    def allocate(self, seq_group: SequenceGroup) -> None:
        seqs = seq_group.get_seqs()
        seq = seqs[0]
        token_ids = seq.get_token_ids()
        block_table: list[PhysicalTokenBlock] = []
        computed = 0
        for i in range(seq.num_logical_blocks()):
            logical = seq.logical_blocks[i]
            if self.enable_prefix_caching and logical.is_full():
                h = self._hash_block(token_ids, i)
                hit = self.cached_blocks.get(h)
                if hit is not None:
                    block_table.append(self.gpu_allocator.fork(hit))
                    computed += self.block_size
                    continue
            block_table.append(self.gpu_allocator.allocate())
        self.block_tables[seq.seq_id] = block_table

        # We must process at least one (block-aligned) chunk of query tokens so
        # the model can produce logits for the final position. If the whole
        # sequence was a prefix-cache hit, step back one full block and make it
        # a freshly-owned block to receive the recomputed KV (never write into a
        # shared cached block).
        if computed >= seq.get_len():
            idx = (computed - self.block_size) // self.block_size
            old = block_table[idx]
            if old.ref_count == 1:
                self._uncache(old)
            self.gpu_allocator.free(old)
            block_table[idx] = self.gpu_allocator.allocate()
            computed -= self.block_size
        seq.num_computed_tokens = computed

        # Other sequences in the group share the prompt blocks (prefix sharing).
        for other in seqs[1:]:
            self.block_tables[other.seq_id] = [self.gpu_allocator.fork(b) for b in block_table]
            other.num_computed_tokens = computed

    def mark_blocks_computed(self, seq: Sequence) -> None:
        """Register freshly-prefilled full prompt blocks for future reuse."""
        if not self.enable_prefix_caching:
            return
        token_ids = seq.get_token_ids()
        block_table = self.block_tables[seq.seq_id]
        num_full_prompt_blocks = seq.get_prompt_len() // self.block_size
        for i in range(num_full_prompt_blocks):
            block = block_table[i]
            if block.block_hash is None:
                h = self._hash_block(token_ids, i)
                block.block_hash = h
                block.num_hashed_tokens = (i + 1) * self.block_size
                self.cached_blocks.setdefault(h, block)

    # -- growth ---------------------------------------------------------------
    def can_append_slot(self, seq_group: SequenceGroup) -> bool:
        # One free block per running sequence is sufficient for one decode step.
        num_running = seq_group.num_seqs(SequenceStatus.RUNNING)
        return self.gpu_allocator.get_num_free_blocks() >= num_running

    def append_slots(self, seq: Sequence) -> tuple[int, int] | None:
        """Ensure a physical slot exists for the newest token.

        Returns a ``(src, dst)`` physical block-number pair when a
        copy-on-write was triggered, else ``None``.
        """
        block_table = self.block_tables[seq.seq_id]
        if len(block_table) < seq.num_logical_blocks():
            block_table.append(self.gpu_allocator.allocate())
            return None
        last = block_table[-1]
        if last.ref_count == 1:
            return None  # exclusively owned -> safe in-place write
        # Shared block about to be mutated -> copy-on-write.
        new_block = self.gpu_allocator.allocate()
        block_table[-1] = new_block
        self._uncache(last)
        self.gpu_allocator.free(last)
        return (last.block_number, new_block.block_number)

    def fork(self, parent: Sequence, child: Sequence) -> None:
        src_table = self.block_tables[parent.seq_id]
        self.block_tables[child.seq_id] = [self.gpu_allocator.fork(b) for b in src_table]
        child.num_computed_tokens = parent.num_computed_tokens

    # -- swapping (preemption tier) ------------------------------------------
    def can_swap_in(self, seq_group: SequenceGroup) -> bool:
        blocks = self._collect_unique_blocks(seq_group, SequenceStatus.SWAPPED)
        return self.gpu_allocator.get_num_free_blocks() >= len(blocks)

    def swap_out(self, seq_group: SequenceGroup) -> dict[int, int]:
        mapping: dict[int, int] = {}  # gpu block number -> cpu block number
        gpu_to_cpu: dict[int, PhysicalTokenBlock] = {}
        for seq in seq_group.get_seqs(SequenceStatus.RUNNING):
            new_table: list[PhysicalTokenBlock] = []
            for gpu_block in self.block_tables[seq.seq_id]:
                cpu_block = gpu_to_cpu.get(gpu_block.block_number)
                if cpu_block is None:
                    cpu_block = self.cpu_allocator.allocate()
                    gpu_to_cpu[gpu_block.block_number] = cpu_block
                    mapping[gpu_block.block_number] = cpu_block.block_number
                else:
                    cpu_block = self.cpu_allocator.fork(cpu_block)
                new_table.append(cpu_block)
                self._uncache(gpu_block)
                self.gpu_allocator.free(gpu_block)
            self.block_tables[seq.seq_id] = new_table
            seq.status = SequenceStatus.SWAPPED
        return mapping

    def swap_in(self, seq_group: SequenceGroup) -> dict[int, int]:
        mapping: dict[int, int] = {}  # cpu block number -> gpu block number
        cpu_to_gpu: dict[int, PhysicalTokenBlock] = {}
        for seq in seq_group.get_seqs(SequenceStatus.SWAPPED):
            new_table: list[PhysicalTokenBlock] = []
            for cpu_block in self.block_tables[seq.seq_id]:
                gpu_block = cpu_to_gpu.get(cpu_block.block_number)
                if gpu_block is None:
                    gpu_block = self.gpu_allocator.allocate()
                    cpu_to_gpu[cpu_block.block_number] = gpu_block
                    mapping[cpu_block.block_number] = gpu_block.block_number
                else:
                    gpu_block = self.gpu_allocator.fork(gpu_block)
                new_table.append(gpu_block)
                self.cpu_allocator.free(cpu_block)
            self.block_tables[seq.seq_id] = new_table
            seq.status = SequenceStatus.RUNNING
        return mapping

    def _collect_unique_blocks(self, seq_group: SequenceGroup, status: SequenceStatus) -> set[int]:
        blocks: set[int] = set()
        for seq in seq_group.get_seqs(status):
            for b in self.block_tables[seq.seq_id]:
                blocks.add(b.block_number)
        return blocks

    # -- teardown -------------------------------------------------------------
    def _uncache(self, block: PhysicalTokenBlock) -> None:
        if block.block_hash is not None and self.cached_blocks.get(block.block_hash) is block:
            del self.cached_blocks[block.block_hash]

    def free(self, seq: Sequence) -> None:
        block_table = self.block_tables.pop(seq.seq_id, None)
        if block_table is None:
            return
        allocator = self.gpu_allocator if block_table[0].device == Device.GPU else self.cpu_allocator
        for block in block_table:
            # A block can be uncached only when its last reference is dropped.
            if block.ref_count == 1:
                self._uncache(block)
            allocator.free(block)

    # -- queries --------------------------------------------------------------
    def get_block_table(self, seq: Sequence) -> list[int]:
        return [b.block_number for b in self.block_tables[seq.seq_id]]

    def get_num_free_gpu_blocks(self) -> int:
        return self.gpu_allocator.get_num_free_blocks()

    def get_num_free_cpu_blocks(self) -> int:
        return self.cpu_allocator.get_num_free_blocks()
