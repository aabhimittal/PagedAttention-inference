"""End-to-end gold standard.

Greedy generation through the paged KV cache (with continuous batching,
block paging and prefix caching) must be *bit-for-bit identical* to greedy
generation that recomputes the full sequence from scratch every step with no
cache at all. If paging were wrong in any block, head, or position, the token
streams would diverge.
"""
import numpy as np

from pagedattn import EngineConfig, GPT, LLMEngine, ModelConfig, SamplingParams
from pagedattn.config import CacheConfig, SchedulerConfig


def _oracle_greedy(model: GPT, prompt, max_tokens):
    """Cache-free reference: recompute everything each step."""
    tokens = list(prompt)
    out = []
    for _ in range(max_tokens):
        logits = model.forward_dense(tokens)[-1]
        nxt = int(np.argmax(logits))
        tokens.append(nxt)
        out.append(nxt)
    return out


def _make_engine(**cache_kwargs):
    model_cfg = ModelConfig(vocab_size=64, hidden_size=64, num_layers=3,
                            num_heads=4, num_kv_heads=2, seed=7)
    cfg = EngineConfig(
        model=model_cfg,
        cache=CacheConfig(block_size=8, num_gpu_blocks=512, num_cpu_blocks=512, **cache_kwargs),
        scheduler=SchedulerConfig(max_num_seqs=64, max_num_batched_tokens=4096),
    )
    model = GPT(model_cfg)
    return LLMEngine(cfg, model=model), model


def test_paged_generation_matches_cachefree_oracle():
    engine, model = _make_engine(enable_prefix_caching=False)
    rng = np.random.default_rng(123)
    prompts = [list(rng.integers(1, 64, size=n)) for n in (5, 17, 33, 8)]
    max_tokens = 24

    params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    outs = engine.generate([list(p) for p in prompts], params)

    for prompt, out in zip(prompts, outs):
        expected = _oracle_greedy(model, prompt, max_tokens)
        assert out.output_token_ids == expected, "paged generation diverged from oracle"
        assert out.finish_reason == "length"


def test_prefix_caching_is_transparent():
    """Turning on prefix caching must not change greedy outputs."""
    engine, model = _make_engine(enable_prefix_caching=True)
    shared = list(np.arange(1, 25))  # 24-token shared prefix (3 full blocks)
    prompts = [shared + [5, 6, 7], shared + [9], shared]
    max_tokens = 16

    params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    outs = engine.generate([list(p) for p in prompts], params)
    for prompt, out in zip(prompts, outs):
        expected = _oracle_greedy(model, prompt, max_tokens)
        assert out.output_token_ids == expected


def test_preemption_recompute_is_transparent():
    """A cache so small it forces preemption-by-recompute must still match."""
    model_cfg = ModelConfig(vocab_size=64, hidden_size=64, num_layers=2,
                            num_heads=4, seed=3)
    cfg = EngineConfig(
        model=model_cfg,
        # Tiny pool -> the scheduler is forced to preempt and re-prefill.
        cache=CacheConfig(block_size=4, num_gpu_blocks=24, num_cpu_blocks=64,
                          enable_prefix_caching=False),
        scheduler=SchedulerConfig(max_num_seqs=32, max_num_batched_tokens=4096,
                                  preemption_mode="recompute"),
    )
    model = GPT(model_cfg)
    engine = LLMEngine(cfg, model=model)

    rng = np.random.default_rng(99)
    prompts = [list(rng.integers(1, 64, size=n)) for n in (6, 9, 7, 5, 8)]
    max_tokens = 20
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    outs = engine.generate([list(p) for p in prompts], params)

    for prompt, out in zip(prompts, outs):
        expected = _oracle_greedy(model, prompt, max_tokens)
        assert out.output_token_ids == expected


def test_preemption_swap_is_transparent():
    """Same, but preemption-by-swap (KV parked on the CPU tier)."""
    model_cfg = ModelConfig(vocab_size=64, hidden_size=48, num_layers=2,
                            num_heads=4, seed=11)
    cfg = EngineConfig(
        model=model_cfg,
        cache=CacheConfig(block_size=4, num_gpu_blocks=24, num_cpu_blocks=128,
                          enable_prefix_caching=False),
        scheduler=SchedulerConfig(max_num_seqs=32, max_num_batched_tokens=4096,
                                  preemption_mode="swap"),
    )
    model = GPT(model_cfg)
    engine = LLMEngine(cfg, model=model)

    rng = np.random.default_rng(1234)
    prompts = [list(rng.integers(1, 64, size=n)) for n in (6, 9, 7, 5, 8)]
    max_tokens = 18
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    outs = engine.generate([list(p) for p in prompts], params)

    for prompt, out in zip(prompts, outs):
        expected = _oracle_greedy(model, prompt, max_tokens)
        assert out.output_token_ids == expected
