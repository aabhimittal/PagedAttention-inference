from pagedattn.block_manager import AllocStatus, BlockSpaceManager
from pagedattn.config import CacheConfig
from pagedattn.sequence import Sequence, SequenceGroup, SequenceStatus


def _mgr(**kw):
    cfg = CacheConfig(block_size=4, num_gpu_blocks=8, num_cpu_blocks=8, **kw)
    return BlockSpaceManager(cfg)


def _group(prompt, block_size=4):
    s = Sequence(prompt, block_size)
    return SequenceGroup([s]), s


def test_allocate_builds_block_table():
    mgr = _mgr(enable_prefix_caching=False)
    group, seq = _group([1, 2, 3, 4, 5])  # 5 tokens -> 2 blocks
    assert mgr.can_allocate(group) == AllocStatus.OK
    mgr.allocate(group)
    assert len(mgr.get_block_table(seq)) == 2
    assert mgr.get_num_free_gpu_blocks() == 6


def test_can_allocate_never_when_prompt_too_large():
    mgr = _mgr(enable_prefix_caching=False)
    # 40 tokens -> 10 blocks > 8 total blocks
    group, _ = _group(list(range(40)))
    assert mgr.can_allocate(group) == AllocStatus.NEVER


def test_append_triggers_new_block():
    mgr = _mgr(enable_prefix_caching=False)
    group, seq = _group([1, 2, 3, 4])  # exactly one full block
    seq.status = SequenceStatus.RUNNING
    mgr.allocate(group)
    assert len(mgr.get_block_table(seq)) == 1
    seq.append_token_id(99)  # starts a new logical block
    cow = mgr.append_slots(seq)
    assert cow is None
    assert len(mgr.get_block_table(seq)) == 2


def test_copy_on_write_on_shared_block():
    mgr = _mgr(enable_prefix_caching=False)
    parent = Sequence([1, 2], block_size=4)
    parent.status = SequenceStatus.RUNNING
    group = SequenceGroup([parent])
    mgr.allocate(group)

    child = Sequence([1, 2], block_size=4)
    child.status = SequenceStatus.RUNNING
    mgr.fork(parent, child)
    shared_block = mgr.get_block_table(parent)[0]
    assert mgr.get_block_table(child)[0] == shared_block  # physically shared

    # Parent writes into the shared (partial) block -> must copy first.
    parent.append_token_id(7)
    cow = mgr.append_slots(parent)
    assert cow is not None
    src, dst = cow
    assert src == shared_block and dst != shared_block
    # Child still maps the original block; parent now maps the copy.
    assert mgr.get_block_table(child)[0] == src
    assert mgr.get_block_table(parent)[0] == dst


def test_prefix_caching_reuses_blocks():
    mgr = _mgr(enable_prefix_caching=True)
    prompt = [1, 2, 3, 4, 5, 6, 7, 8]  # 2 full blocks
    g1, s1 = _group(prompt)
    mgr.allocate(g1)
    mgr.mark_blocks_computed(s1)
    free_after_first = mgr.get_num_free_gpu_blocks()

    g2, s2 = _group(prompt + [9])  # shares the 2 cached blocks, adds a 3rd
    mgr.allocate(g2)
    # Two blocks were reused (forked), so only one new block was consumed.
    assert mgr.get_num_free_gpu_blocks() == free_after_first - 1
    assert mgr.get_block_table(s2)[:2] == mgr.get_block_table(s1)
    assert s2.num_computed_tokens == 8


def test_swap_out_and_in_roundtrip():
    mgr = _mgr(enable_prefix_caching=False)
    group, seq = _group([1, 2, 3, 4, 5])
    seq.status = SequenceStatus.RUNNING
    mgr.allocate(group)
    gpu_before = mgr.get_num_free_gpu_blocks()

    out_map = mgr.swap_out(group)
    assert seq.status == SequenceStatus.SWAPPED
    assert len(out_map) == 2
    assert mgr.get_num_free_gpu_blocks() == gpu_before + 2

    in_map = mgr.swap_in(group)
    assert seq.status == SequenceStatus.RUNNING
    assert len(in_map) == 2
    assert mgr.get_num_free_gpu_blocks() == gpu_before
