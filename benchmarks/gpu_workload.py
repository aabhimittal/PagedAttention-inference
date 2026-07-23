"""GPU (or CPU) benchmark for the PyTorch backend.

Runs a realistic ShareGPT-like trace through ``TorchLLMEngine`` and reports
throughput and peak KV-cache memory efficiency. On a CUDA device it also
reports the actual allocated GPU memory.

    python -m benchmarks.gpu_workload --requests 128 --gpu-blocks 2048
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from pagedattn import EngineConfig, SamplingParams
from pagedattn.config import CacheConfig, ModelConfig, SchedulerConfig
from pagedattn_gpu import GPTTorch, TorchLLMEngine


def sample_trace(n: int, seed: int):
    rng = np.random.default_rng(seed)
    prompts = np.clip(rng.lognormal(4.2, 0.8, n), 4, 512).astype(int)
    outs = np.clip(rng.lognormal(3.6, 0.9, n), 4, 256).astype(int)
    return [(list(rng.integers(1, 256, size=int(prompts[i]))), int(outs[i])) for i in range(n)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--requests", type=int, default=128)
    ap.add_argument("--gpu-blocks", type=int, default=2048)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = EngineConfig(
        model=ModelConfig(vocab_size=256, hidden_size=256, num_layers=6,
                          num_heads=8, num_kv_heads=2, seed=0),
        cache=CacheConfig(block_size=args.block_size, num_gpu_blocks=args.gpu_blocks,
                          num_cpu_blocks=args.gpu_blocks, enable_prefix_caching=True),
        scheduler=SchedulerConfig(max_num_seqs=256, max_num_batched_tokens=8192),
    )
    engine = TorchLLMEngine(cfg, model=GPTTorch(cfg.model), device=device)

    trace = sample_trace(args.requests, args.seed)
    for prompt, out_len in trace:
        engine.add_request(prompt, SamplingParams(temperature=0.0, max_tokens=out_len))

    total_output = sum(o for _, o in trace)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()

    t0 = time.perf_counter()
    while engine.has_unfinished():
        engine.step()
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    print("=" * 60)
    print(f"PagedAttention GPU benchmark  (device={device})")
    print("=" * 60)
    print(f"requests           : {args.requests}")
    print(f"output tokens      : {total_output}")
    print(f"wall time          : {elapsed:.2f} s")
    print(f"throughput         : {args.requests / elapsed:.1f} req/s, "
          f"{total_output / elapsed:.0f} tok/s")
    if device == "cuda":
        print(f"peak GPU memory    : {torch.cuda.max_memory_allocated() / 1e6:.1f} MB")
        print(f"  device           : {torch.cuda.get_device_name(0)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
