import pytest

from pagedattn.block import Device
from pagedattn.block_allocator import BlockAllocator, OutOfMemoryError


def test_allocate_and_free_roundtrip():
    alloc = BlockAllocator(Device.GPU, block_size=16, num_blocks=4)
    assert alloc.get_num_free_blocks() == 4
    blocks = [alloc.allocate() for _ in range(4)]
    assert alloc.get_num_free_blocks() == 0
    with pytest.raises(OutOfMemoryError):
        alloc.allocate()
    for b in blocks:
        alloc.free(b)
    assert alloc.get_num_free_blocks() == 4


def test_refcount_and_fork():
    alloc = BlockAllocator(Device.GPU, block_size=16, num_blocks=2)
    b = alloc.allocate()
    assert b.ref_count == 1
    alloc.fork(b)
    assert b.ref_count == 2
    assert alloc.get_num_free_blocks() == 1
    # First free only drops a shared reference; block is not reusable yet.
    alloc.free(b)
    assert b.ref_count == 1
    assert alloc.get_num_free_blocks() == 1
    alloc.free(b)
    assert b.ref_count == 0
    assert alloc.get_num_free_blocks() == 2


def test_double_free_raises():
    alloc = BlockAllocator(Device.GPU, block_size=16, num_blocks=1)
    b = alloc.allocate()
    alloc.free(b)
    with pytest.raises(ValueError):
        alloc.free(b)
