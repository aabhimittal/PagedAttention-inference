# PagedAttention serving playground — Cloudflare Worker

An edge-hosted, interactive demo of the PagedAttention serving machinery, plus
**real GPU-backed text generation** on Cloudflare's free tier.

It has three parts, all served from one Worker:

1. **Continuous-batching simulation** — a TypeScript port of the paging core
   (`web/src/paged.ts`: ref-counted block allocator, per-sequence block tables,
   copy-on-write, and an FCFS scheduler with preemption-by-recompute). The UI
   animates physical KV blocks coloured per request, cache occupancy over time,
   preemptions, and **memory efficiency vs. naive max-length pre-allocation**.
2. **Attention-kernel correctness (at the edge)** — gathers K/V from a shuffled,
   non-contiguous block table and checks that causal attention matches the dense
   computation. Max abs diff is `0`.
3. **Real generation via Workers AI** — `POST /api/generate` calls
   `@cf/meta/llama-3.1-8b-instruct` on Cloudflare's GPUs (free allocation:
   **10,000 neurons/day**). PagedAttention is the KV-cache technique that makes
   this style of serverless LLM serving memory-efficient; parts 1–2 visualize
   the technique, part 3 shows the real inference it powers.

## Honest scoping

Cloudflare's free GPU (**Workers AI**) runs *Cloudflare-hosted models* via
`env.AI.run(...)`. It is **not** a place to run this repo's own NumPy/CUDA
PagedAttention kernels — Workers/Pages are CPU-only V8 isolates, and Workers AI
won't execute arbitrary GPU code. So this demo does the honest, possible thing:
it runs the paging **logic** and the attention **correctness check** in the edge
runtime (CPU), and uses Workers AI for the real GPU **inference**. To run the
Python engine itself on a GPU, use a free tier that allows custom code (Colab,
Kaggle, Modal) with a PyTorch backend.

## Run locally

```bash
cd web
npm install
npm run dev          # http://localhost:8787  (Workers AI calls bill your account, even in dev)
```

`npm run typecheck` runs `tsc --noEmit`.

## Deploy (free plan)

```bash
cd web
npm install
npx wrangler login          # opens a browser; one-time
npm run deploy              # wrangler deploy -> https://paged-attention-demo.<subdomain>.workers.dev
```

The `[ai]` binding in `wrangler.toml` provisions `env.AI` automatically — no API
key needed. The simulation and the attention check cost nothing; only
`/api/generate` consumes neurons (well within the free 10k/day for light use).

## Routes

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | the visualizer UI |
| `/api/simulate` | POST | run the paging/scheduler simulation; returns per-step stats |
| `/api/verify` | GET | paged-vs-dense attention equivalence (`maxAbsDiff`) |
| `/api/generate` | POST | real generation via Workers AI (`{prompt, model?, maxTokens?}`) |

## Files

```
web/
  wrangler.toml     Worker config + [ai] binding
  package.json      wrangler / typescript dev deps
  tsconfig.json
  src/
    paged.ts        block allocator, block manager, scheduler, attention check
    worker.ts       fetch handler + routes (incl. Workers AI)
    ui.ts           the single-page visualizer (HTML/CSS/JS)
```
