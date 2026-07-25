"""Correctness of the PyTorch/GPU backend.

Same discipline as the NumPy tests: paged generation must equal cache-free
recomputation. We also cross-check the torch backend against the *already
proven* NumPy oracle by copying identical weights into both.

Skipped entirely if torch isn't installed (keeps the core CI numpy-only).
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pagedattn import GPT, EngineConfig, ModelConfig, SamplingParams
from pagedattn.config import CacheConfig, SchedulerConfig
from pagedattn_gpu import GPTTorch, TorchLLMEngine
from pagedattn_gpu.attention_torch import dense_attention, paged_attention, write_kv_to_cache


def _cfg():
    model_cfg = ModelConfig(vocab_size=64, hidden_size=64, num_layers=3,
                            num_heads=4, num_kv_heads=2, seed=7)
    return EngineConfig(
        model=model_cfg,
        cache=CacheConfig(block_size=8, num_gpu_blocks=256, num_cpu_blocks=256,
                          enable_prefix_caching=False),
        scheduler=SchedulerConfig(max_num_seqs=64, max_num_batched_tokens=4096),
    )


def test_torch_paged_kernel_equals_dense():
    torch.manual_seed(0)
    block_size, num_heads, num_kv_heads, head_dim = 4, 6, 2, 8
    T, scale = 23, 1.0 / np.sqrt(8)
    nqpkv = num_heads // num_kv_heads
    q = torch.randn(T, num_heads, head_dim)
    k = torch.randn(T, num_kv_heads, head_dim)
    v = torch.randn(T, num_kv_heads, head_dim)

    key_cache = torch.zeros(32, block_size, num_kv_heads, head_dim)
    value_cache = torch.zeros(32, block_size, num_kv_heads, head_dim)
    block_table = [7, 3, 19, 0, 28, 11][: (T + block_size - 1) // block_size]
    slots = [(block_table[p // block_size], p % block_size) for p in range(T)]
    write_kv_to_cache(key_cache, value_cache, slots, k, v)

    paged = paged_attention(q, key_cache, value_cache, block_table, T, scale, nqpkv)
    dense = dense_attention(q, k, v, scale, nqpkv)
    assert torch.allclose(paged, dense, atol=1e-5)


def test_torch_paged_generation_equals_dense_oracle():
    cfg = _cfg()
    model = GPTTorch(cfg.model)
    engine = TorchLLMEngine(cfg, model=model, device="cpu")

    rng = np.random.default_rng(123)
    prompts = [list(rng.integers(1, 64, size=n)) for n in (5, 17, 33, 8)]
    max_tokens = 20
    outs = engine.generate([list(p) for p in prompts],
                           SamplingParams(temperature=0.0, max_tokens=max_tokens))

    for prompt, out in zip(prompts, outs):
        tokens = list(prompt)
        expected = []
        for _ in range(max_tokens):
            logits = model.forward_dense(tokens)[-1]
            nxt = int(torch.argmax(logits).item())
            tokens.append(nxt); expected.append(nxt)
        assert out.output_token_ids == expected


def test_torch_matches_numpy_oracle_same_weights():
    """Copy identical weights into both backends; greedy outputs must agree."""
    cfg = _cfg()
    np_model = GPT(cfg.model)
    torch_model = GPTTorch.from_numpy(np_model, device="cpu")
    engine = TorchLLMEngine(cfg, model=torch_model, device="cpu")

    rng = np.random.default_rng(7)
    prompts = [list(rng.integers(1, 64, size=n)) for n in (6, 12, 20)]
    max_tokens = 16
    outs = engine.generate([list(p) for p in prompts],
                           SamplingParams(temperature=0.0, max_tokens=max_tokens))

    for prompt, out in zip(prompts, outs):
        tokens = list(prompt)
        expected = []
        for _ in range(max_tokens):
            logits = np_model.forward_dense(tokens)[-1]
            nxt = int(np.argmax(logits))
            tokens.append(nxt); expected.append(nxt)
        assert out.output_token_ids == expected, "torch backend diverged from numpy oracle"


def test_torch_preemption_recompute_transparent():
    model_cfg = ModelConfig(vocab_size=64, hidden_size=48, num_layers=2, num_heads=4, seed=3)
    cfg = EngineConfig(
        model=model_cfg,
        cache=CacheConfig(block_size=4, num_gpu_blocks=24, num_cpu_blocks=64,
                          enable_prefix_caching=False),
        scheduler=SchedulerConfig(preemption_mode="recompute"),
    )
    model = GPTTorch(model_cfg)
    engine = TorchLLMEngine(cfg, model=model, device="cpu")
    rng = np.random.default_rng(99)
    prompts = [list(rng.integers(1, 64, size=n)) for n in (6, 9, 7, 5, 8)]
    max_tokens = 18
    outs = engine.generate([list(p) for p in prompts],
                           SamplingParams(temperature=0.0, max_tokens=max_tokens))
    for prompt, out in zip(prompts, outs):
        tokens = list(prompt)
        expected = []
        for _ in range(max_tokens):
            nxt = int(torch.argmax(model.forward_dense(tokens)[-1]).item())
            tokens.append(nxt); expected.append(nxt)
        assert out.output_token_ids == expected
