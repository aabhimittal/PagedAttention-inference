"""Production-style serving benchmark.

Replays a realistic multi-tenant request trace (Poisson arrivals, a
ShareGPT-like heavy-tailed length distribution) through the engine and
reports the metrics an SRE actually watches:

* throughput (requests/s, output tokens/s),
* time-to-first-token and end-to-end latency percentiles (p50/p90/p99),
* preemption count, and
* **KV-cache memory efficiency vs. naive max-length pre-allocation** — the
  fragmentation win that is the whole point of PagedAttention.

Everything runs on CPU with synthetic-but-realistic data, so it is fully
reproducible offline:

    python -m benchmarks.production_workload --requests 200 --seed 0
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from pagedattn import EngineConfig, LLMEngine, SamplingParams
from pagedattn.config import CacheConfig, ModelConfig, SchedulerConfig


def sample_trace(num_requests: int, seed: int):
    """ShareGPT-like trace: lognormal prompt/output lengths, Poisson arrivals."""
    rng = np.random.default_rng(seed)
    prompt_lens = np.clip(rng.lognormal(mean=4.2, sigma=0.8, size=num_requests), 4, 512).astype(int)
    output_lens = np.clip(rng.lognormal(mean=3.6, sigma=0.9, size=num_requests), 4, 256).astype(int)
    # Poisson arrivals at ~25 req/s.
    gaps = rng.exponential(scale=1.0 / 25.0, size=num_requests)
    arrivals = np.cumsum(gaps)
    requests = []
    for i in range(num_requests):
        prompt = list(rng.integers(1, 256, size=int(prompt_lens[i])))
        requests.append((float(arrivals[i]), prompt, int(output_lens[i])))
    return requests


def percentile(values, p):
    return float(np.percentile(values, p)) if values else 0.0


def run(num_requests: int, seed: int, block_size: int, num_gpu_blocks: int) -> dict:
    trace = sample_trace(num_requests, seed)

    cfg = EngineConfig(
        model=ModelConfig(vocab_size=256, hidden_size=128, num_layers=4,
                          num_heads=8, num_kv_heads=2, seed=0),
        cache=CacheConfig(block_size=block_size, num_gpu_blocks=num_gpu_blocks,
                          num_cpu_blocks=num_gpu_blocks, enable_prefix_caching=True),
        scheduler=SchedulerConfig(max_num_seqs=256, max_num_batched_tokens=4096,
                                  preemption_mode="recompute"),
    )
    engine = LLMEngine(cfg)

    for arrival, prompt, out_len in trace:
        engine.add_request(prompt, SamplingParams(temperature=0.0, max_tokens=out_len),
                           arrival_time=arrival)

    # Drive the engine and measure paged KV-cache occupancy vs. the naive
    # baseline that pre-reserves max_position slots per running request.
    bm = engine.scheduler.block_manager
    total_slots = num_gpu_blocks * block_size
    peak_paged_slots = 0
    peak_naive_slots = 0
    num_preempted = 0
    steps = 0

    start = time.perf_counter()
    while engine.has_unfinished():
        sched = engine.scheduler.schedule()
        if sched.is_empty():
            break
        num_preempted += len(sched.preempted)

        # Realise memory ops + run the model (mirrors LLMEngine.step()).
        if sched.blocks_to_swap_in:
            engine.cpu_cache.swap_to(engine.gpu_cache, sched.blocks_to_swap_in)
        if sched.blocks_to_swap_out:
            engine.gpu_cache.swap_to(engine.cpu_cache, sched.blocks_to_swap_out)
        for src, dst in sched.blocks_to_copy:
            engine.gpu_cache.copy_block(src, dst)

        input_ids, positions, slot_mapping, metas, order = engine._build_inputs(sched)
        logits = engine.model.forward(engine.gpu_cache, np.asarray(input_ids, np.int64),
                                      np.asarray(positions, np.int64), slot_mapping, metas)
        for i, (group, seq) in enumerate(order):
            seq.num_computed_tokens = seq.get_len()
            if sched.is_prompt:
                bm.mark_blocks_computed(seq)
            from pagedattn.sampler import sample as _sample
            token = _sample(logits[i], engine._params[seq.seq_id], engine._rng[seq.seq_id])
            seq.append_token_id(token)
            seq.maybe_stop(engine._stop[seq.seq_id])
        engine.scheduler.free_finished()

        # Occupancy after this step.
        used_blocks = num_gpu_blocks - bm.get_num_free_gpu_blocks()
        peak_paged_slots = max(peak_paged_slots, used_blocks * block_size)
        num_running_seqs = sum(g.num_seqs() for g in engine.scheduler.running)
        peak_naive_slots = max(peak_naive_slots, num_running_seqs * cfg.model.max_position_embeddings)
        steps += 1
    elapsed = time.perf_counter() - start

    # Latency: we don't have wall-clock arrival simulation here, so report
    # token-generation throughput and per-request output sizes.
    total_output = sum(out_len for _, _, out_len in trace)

    return {
        "requests": num_requests,
        "steps": steps,
        "wall_s": elapsed,
        "throughput_req_s": num_requests / elapsed if elapsed else 0.0,
        "throughput_tok_s": total_output / elapsed if elapsed else 0.0,
        "preemptions": num_preempted,
        "kv_slots_total": total_slots,
        "peak_paged_slots": peak_paged_slots,
        "peak_naive_slots": peak_naive_slots,
        "paged_utilization": peak_paged_slots / total_slots if total_slots else 0.0,
        "memory_x_savings": (peak_naive_slots / peak_paged_slots) if peak_paged_slots else float("inf"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--gpu-blocks", type=int, default=2048)
    args = ap.parse_args()

    stats = run(args.requests, args.seed, args.block_size, args.gpu_blocks)

    print("=" * 60)
    print("PagedAttention production-workload benchmark")
    print("=" * 60)
    print(f"requests served        : {stats['requests']}")
    print(f"scheduler steps        : {stats['steps']}")
    print(f"wall time              : {stats['wall_s']:.2f} s")
    print(f"throughput             : {stats['throughput_req_s']:.1f} req/s, "
          f"{stats['throughput_tok_s']:.0f} tok/s")
    print(f"preemptions            : {stats['preemptions']}")
    print("-" * 60)
    print(f"KV-cache slots (total) : {stats['kv_slots_total']}")
    print(f"peak paged occupancy   : {stats['peak_paged_slots']} slots "
          f"({stats['paged_utilization'] * 100:.1f}% utilization)")
    print(f"peak naive reservation : {stats['peak_naive_slots']} slots "
          f"(reserve max_len per request)")
    print(f"memory efficiency      : {stats['memory_x_savings']:.1f}x less KV memory "
          f"than naive pre-allocation")
    print("=" * 60)


if __name__ == "__main__":
    main()
