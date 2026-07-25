# CLAUDE.md — PagedAttention-inference

Guidance for Claude Code sessions working on this repo.

## What this project is
A dependency-light, **CPU-runnable reference implementation of PagedAttention**
(a "mini-vLLM"). The point is the *serving/memory machinery* — paged KV cache,
block tables, copy-on-write, prefix caching, continuous-batching scheduler with
preemption — not a state-of-the-art model. Core package: `pagedattn/`.

## Conventions (please preserve)
- **NumPy only.** The runtime dependency is `numpy` (see `requirements.txt`).
  Do **not** add `torch`, `transformers`, `huggingface_hub`, or `safetensors`
  to the core package. Keep it importable and testable on CPU with no network.
- **Model weights are randomly initialised** from a fixed seed
  (`pagedattn/model.py`, `np.random.default_rng(config.seed)`). Generated text
  is intentionally not meaningful; this repo proves the *cache* is correct, not
  that the model is good. Random weights make the correctness test harsher, not
  weaker — keep it this way unless explicitly asked for real weights.
- **Correctness is proven, not asserted.** The gold-standard invariant: greedy
  generation through the full paged stack must be **bit-for-bit identical** to
  cache-free recomputation (`tests/test_engine_equivalence.py`). Any change to
  attention, paging, the block manager, or the scheduler must keep all
  equivalence tests green.
- Match the existing style: small modules, dataclass configs, docstrings that
  explain the *why* and the analogy to vLLM / OS virtual memory.

## Commands
- Install dev deps: `pip install -e ".[dev]"`
- Run tests (fast, CPU, <2s): `pytest -q`
- Quickstart demo: `python -m examples.quickstart`
- Production benchmark: `python -m benchmarks.production_workload --requests 120 --gpu-blocks 1024`
  - Push into the preemption regime with a small cache, e.g. `--gpu-blocks 96`.

## GPU backend (`pagedattn_gpu/`, PyTorch — optional, separate from core)
- Reuses the pure-Python scheduler/block-manager from `pagedattn/` unchanged;
  only KV cache, attention, and model forward are torch (CPU or CUDA). Keep the
  two backends behavior-identical — mirror any core numeric change here.
- Torch/transformers live ONLY in this package and the `[gpu]`/`[hf]` extras;
  never import them from `pagedattn/`.
- Real GPT-2 loads via `GPTTorch.from_pretrained_gpt2` (needs network — use on
  Colab/Kaggle, not the restricted web env). Mapping is verified against HF's
  own forward in `tests/test_gpt2_mapping.py` (no download; builds from config).
- Tests are `pytest.importorskip`-gated so core CI stays numpy-only. Run the GPU
  path locally with CPU torch: `pip install -e ".[hf]"` then `pytest -q`.
- Colab demo: `notebooks/colab_gpu_demo.ipynb`. GPU benchmark:
  `python -m benchmarks.gpu_workload --requests 128 --gpu-blocks 2048`.

## Web demo (`web/`, Cloudflare Worker — separate from the Python core)
- A TypeScript port of the paging core + an interactive visualizer, plus real
  generation via **Workers AI** (Cloudflare's free GPU tier, 10k neurons/day).
- Keep it a faithful mirror of `pagedattn/`; do not let the two diverge in logic.
- Cloudflare's free GPU runs *Cloudflare's own* models via `env.AI.run(...)`; it
  **cannot** run this repo's kernels (Workers/Pages are CPU-only). Frame it that
  way — the demo visualizes the technique and uses Workers AI for real inference.
- Local: `cd web && npm install && npm run dev`. Deploy: `npm run deploy`
  (needs `wrangler login`). Typecheck: `npm run typecheck`.

## Git
- Develop on `claude/paged-attention-inference-x84eyi` (or as instructed).
- Run `pytest -q` before committing. Do not open a PR unless asked.

## Environment note (Claude Code on the web only)
This repo is often worked on in a **cloud web environment with restricted
network egress**:
- **Blocked:** direct downloads from the Hugging Face Hub (`huggingface.co` /
  its LFS CDN) and similar model-weight hosts. `torch` CPU wheels are large and
  unnecessary here.
- **Reachable:** PyPI (so `pip install` works) and GitHub.
- Implication: **don't try to fetch real model weights at runtime in that env** —
  it will fail with `LocalEntryNotFoundError`. Use the built-in random weights.
- This is an *environment* setting (the network policy chosen at environment
  creation), not something this file can change. To actually allow the Hub,
  recreate/configure the web environment's network policy. Docs:
  https://code.claude.com/docs/en/claude-code-on-the-web
- On a normal local machine the Hub is reachable as usual; this caveat is
  specific to the restricted web environment.
