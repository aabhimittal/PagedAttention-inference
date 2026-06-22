from pagedattn.config import CacheConfig, SchedulerConfig
from pagedattn.scheduler import Scheduler
from pagedattn.sequence import Sequence, SequenceGroup, SequenceStatus


def _scheduler(num_gpu_blocks=8, max_num_batched_tokens=64, max_num_seqs=8, mode="recompute"):
    return Scheduler(
        SchedulerConfig(max_num_seqs=max_num_seqs,
                        max_num_batched_tokens=max_num_batched_tokens,
                        preemption_mode=mode),
        CacheConfig(block_size=4, num_gpu_blocks=num_gpu_blocks, num_cpu_blocks=32,
                    enable_prefix_caching=False),
    )


def _group(prompt):
    return SequenceGroup([Sequence(prompt, block_size=4)])


def test_prefill_then_decode_phases():
    sched = _scheduler()
    sched.add_seq_group(_group([1, 2, 3]))
    sched.add_seq_group(_group([4, 5, 6, 7]))

    # First schedule is a prefill batch.
    out = sched.schedule()
    assert out.is_prompt is True
    assert len(out.scheduled) == 2
    assert len(sched.running) == 2

    # Simulate one generated token per sequence so decode has something to do.
    for group in sched.running:
        for seq in group.get_seqs():
            seq.num_computed_tokens = seq.get_len()
            seq.append_token_id(42)

    out2 = sched.schedule()
    assert out2.is_prompt is False
    assert len(out2.scheduled) == 2


def test_token_budget_limits_prefill_batch():
    sched = _scheduler(max_num_batched_tokens=4)
    sched.add_seq_group(_group([1, 2, 3]))   # 3 tokens, fits
    sched.add_seq_group(_group([4, 5, 6]))   # would exceed the 4-token budget
    out = sched.schedule()
    assert len(out.scheduled) == 1
    assert len(sched.waiting) == 1


def test_preemption_by_recompute_under_pressure():
    # 8 blocks * 4 = 32 token-slots. Three long sequences will overflow during
    # decode and force a preemption.
    sched = _scheduler(num_gpu_blocks=8, mode="recompute")
    for _ in range(3):
        sched.add_seq_group(_group([1, 2, 3, 4, 5, 6, 7, 8]))  # 2 blocks each
    out = sched.schedule()
    assert len(out.scheduled) == 3  # all admitted (6 of 8 blocks used)

    # Grow each sequence until blocks run out, forcing the scheduler to preempt.
    preempted_seen = False
    for _ in range(20):
        for group in list(sched.running):
            for seq in group.get_seqs(SequenceStatus.RUNNING):
                seq.num_computed_tokens = seq.get_len()
                seq.append_token_id(1)
        out = sched.schedule()
        if out.preempted:
            preempted_seen = True
            break
    assert preempted_seen, "expected the scheduler to preempt under memory pressure"
    # A recompute-preempted group goes back to the waiting queue.
    assert len(sched.waiting) >= 1
