# PagedAttention-inference

A dependency-light, **CPU-runnable reference implementation of PagedAttention** —
the KV-cache memory-management technique that powers [vLLM](https://github.com/vllm-project/vllm)
and is now standard across production LLM serving stacks. This repo is a
"mini-vLLM": it reproduces the parts of an industrial inference engine that
actually make PagedAttention valuable, in ~1.5k lines of pure NumPy, with the
correctness of the paging machinery **proven by tests** rather than asserted.

> **Why it matters.** In naive LLM serving, each request reserves a contiguous
> KV-cache region sized for its *maximum* possible length. Real requests are
> short and variable, so 60–80% of that memory is wasted on internal
> fragmentation, which caps how many requests you can batch — and batch size is
> what determines serving throughput. PagedAttention stores the KV cache in
> fixed-size **blocks** (like OS virtual-memory pages) mapped through a
> per-sequence **block table**, so memory is allocated on demand and shared
> across requests. This is the single biggest lever in modern LLM inference
> economics.

---

## What's implemented

This is a faithful, end-to-end serving engine, not just an attention kernel:

| Component | File | What it does |
|---|---|---|
| **Paged attention kernel** | `attention.py` | Causal attention reading KV from non-contiguous physical blocks via a block table (prefill + decode). |
| **Reference-counted block pool** | `block_allocator.py` | Page-frame allocator with ref counts enabling **copy-on-write**. |
| **Block-space manager** | `block_manager.py` | Per-sequence block tables, on-demand growth, COW, **automatic prefix caching** (content-hashed blocks), and **swap** to a CPU tier. |
| **Continuous-batching scheduler** | `scheduler.py` | FCFS admission under a token budget, per-step decode, and **preemption** by recompute or swap under memory pressure. |
| **Tiny GPT model** | `model.py` | Decoder-only transformer with **grouped-query attention (GQA)**; offers both a paged/batched forward and a cache-free oracle forward. |
| **LLMEngine** | `engine.py` | `add_request` / `step` / `generate`, wiring scheduler + paged KV cache + model + sampler. |

Modern-serving features included: continuous (in-flight) batching, GQA,
automatic prefix caching, copy-on-write prefix sharing, preemption-by-recompute,
preemption-by-swap, and a configurable two-tier (GPU/CPU) block cache.

## The correctness guarantee

The central risk in any paged KV-cache implementation is a subtle indexing bug
— a wrong block, head, offset, or mask — that silently corrupts a few tokens.
This repo pins correctness down with an **equivalence oracle**:

> Greedy generation through the full paged stack (continuous batching + paging +
> prefix caching + preemption) is **bit-for-bit identical** to greedy generation
> that recomputes the entire sequence from scratch every step with no cache at all.

If any block were mismapped, the token streams would diverge. This is checked in
`tests/test_engine_equivalence.py` for four configurations: plain paging, prefix
caching on, preemption-by-recompute (tiny cache), and preemption-by-swap. The
kernel itself is also checked directly against dense attention over deliberately
shuffled, non-contiguous block tables (`tests/test_attention_correctness.py`).

```bash
pip install -e ".[dev]"
pytest -q          # 18 tests, all CPU, < 2s
```

## Production-workflow benchmark

`benchmarks/production_workload.py` replays a realistic multi-tenant trace —
**Poisson arrivals** and a **ShareGPT-like heavy-tailed** distribution of prompt
and output lengths — through the engine and measures the metric that justifies
PagedAttention in production: KV-cache memory efficiency versus the naive
baseline that pre-reserves `max_len` slots per in-flight request.

```bash
python -m benchmarks.production_workload --requests 120 --gpu-blocks 1024 --block-size 16
```

```
============================================================
PagedAttention production-workload benchmark
============================================================
requests served        : 120
scheduler steps        : 258
throughput             : 8.1 req/s, 387 tok/s
preemptions            : 0
------------------------------------------------------------
KV-cache slots (total) : 16384
peak paged occupancy   : 12240 slots (74.7% utilization)
peak naive reservation : 245760 slots (reserve max_len per request)
memory efficiency      : 20.1x less KV memory than naive pre-allocation
============================================================
```

The paged cache runs at ~75% utilization while the naive scheme would need
**~20× more KV memory** for the same concurrent workload — i.e. on the same
hardware you fit ~20× the batch, which is the throughput multiplier vLLM is
known for. (Shrink `--gpu-blocks` to push the engine into the preemption regime
and watch the scheduler swap/recompute to make progress without OOM.)

## Quickstart

```python
from pagedattn import LLMEngine, EngineConfig, SamplingParams
from pagedattn.config import ModelConfig, CacheConfig

engine = LLMEngine(EngineConfig(
    model=ModelConfig(vocab_size=256, hidden_size=128, num_layers=4,
                      num_heads=8, num_kv_heads=2),
    cache=CacheConfig(block_size=16, num_gpu_blocks=512),
))

engine.add_request([10, 11, 12, 13], SamplingParams(max_tokens=32))
engine.add_request([20, 21],          SamplingParams(max_tokens=16))
while engine.has_unfinished():
    for out in engine.step():
        print(out.request_id, out.output_token_ids)
```

See `examples/quickstart.py` for a byte-tokenizer text demo.

> **On "real data".** The model weights here are randomly initialised, so the
> *generated text* is not meaningful — this repo deliberately focuses on the
> serving/memory machinery, which is model-agnostic and the actual subject of
> PagedAttention. The architecture loads cleanly onto real GPT-2-class weights
> (learned positional embeddings, GQA-capable attention, tied embeddings); the
> CPU/NumPy reference simply keeps the whole system reproducible in CI without a
> GPU or network access.

## How paging works here

```
Logical view (sequence)         Block table            Physical KV pool
[t0 t1 t2 t3 | t4 t5 t6 t7 | t8] ──> [ #7, #3, #19 ] ──> #3  #7  #19 ... (non-contiguous)
   block 0       block 1     b2

write:  reshape_and_cache  -> scatter new tokens' K,V into their slots
read :  gather via block table -> causal softmax attention (paged_attention)
share:  fork() bumps ref_count; a write to a shared block triggers copy-on-write
grow :  append_slots() allocates a new physical block only when the last fills
```

## Run on a real GPU (PyTorch backend)

The paging + scheduling core is pure Python, so a **PyTorch backend**
(`pagedattn_gpu/`) reuses it verbatim and runs the KV cache, attention kernel,
and model forward on CPU or **CUDA** — the same serving stack on a real GPU.

```python
import torch
from pagedattn import EngineConfig, SamplingParams
from pagedattn_gpu import GPTTorch, TorchLLMEngine

cfg = EngineConfig()                       # small demo model
engine = TorchLLMEngine(cfg, model=GPTTorch(cfg.model),
                        device="cuda" if torch.cuda.is_available() else "cpu")
engine.add_request([10, 11, 12, 13], SamplingParams(max_tokens=32))
while engine.has_unfinished():
    for out in engine.step():
        print(out.output_token_ids)
```

Real **GPT-2** loads directly (its architecture matches this one), so generation
is genuinely coherent — the weight mapping is checked against Hugging Face's own
forward to `<1e-3` logits in the test suite:

```python
gpt2, tok = GPTTorch.from_pretrained_gpt2("gpt2", device="cuda")   # needs network
```

- **One-click free GPU:** [`notebooks/colab_gpu_demo.ipynb`](notebooks/colab_gpu_demo.ipynb)
  — install, prove paged == cache-free on the GPU, generate real GPT-2 text, and
  benchmark. Runs on a free Colab T4 (also Kaggle / Modal).
- **Benchmark:** `python -m benchmarks.gpu_workload --requests 128 --gpu-blocks 2048`
  (reports throughput and, on CUDA, peak GPU memory).
- **Install:** `pip install -e ".[gpu]"` (torch) or `".[hf]"` (torch + transformers
  for real GPT-2). The NumPy core stays dependency-free; torch lives only in
  `pagedattn_gpu/`.

The torch backend carries the same correctness guarantee: paged generation is
identical to cache-free recomputation, *and* it matches the proven NumPy oracle
weight-for-weight (`tests/test_torch_backend.py`, skipped if torch is absent).

## Interactive demo (Cloudflare Worker + free GPU)

`web/` is an edge-hosted playground that ships on Cloudflare's **free** plan
(`cd web && npm install && npx wrangler login && npm run deploy`). It serves:

- an **interactive visualizer** of the paging machinery — a TypeScript port of
  the block allocator / block tables / continuous-batching scheduler, animating
  physical KV blocks per request, occupancy, preemptions, and the memory-vs-naive
  efficiency number;
- an **edge attention-correctness check** (paged == dense, `maxAbsDiff = 0`); and
- **real GPU-backed generation via Workers AI** (`@cf/meta/llama-3.1-8b-instruct`,
  free 10,000 neurons/day).

> Honest scoping: Cloudflare's free GPU (Workers AI) runs *Cloudflare-hosted*
> models via `env.AI.run(...)`; it cannot execute this repo's own kernels
> (Workers/Pages are CPU-only). So the demo runs the paging **logic** and the
> attention **check** at the edge and uses Workers AI for the real GPU
> **inference** — the technique visualized next to the inference it powers. See
> [`web/README.md`](web/README.md).

## Layout

```
pagedattn/      core engine (config, blocks, allocator, manager, kv cache,
                attention kernel, model, sampler, scheduler, engine, tokenizer)
pagedattn_gpu/  PyTorch backend (CPU/CUDA): reuses the core scheduler/paging,
                torch KV cache + attention + model, real GPT-2 loader
tests/          unit tests + equivalence oracle (numpy + torch + GPT-2 mapping)
benchmarks/     production-workload trace replay + memory report; GPU benchmark
examples/       quickstart
notebooks/      colab_gpu_demo.ipynb — run on a free GPU end-to-end
web/            Cloudflare Worker: interactive visualizer + Workers AI generation
```

## References

- Kwon et al., *Efficient Memory Management for Large Language Model Serving with
  PagedAttention* (SOSP 2023) — the vLLM paper.

## License

MIT — see [LICENSE](LICENSE).
