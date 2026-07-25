/**
 * Cloudflare Worker: PagedAttention serving playground.
 *
 * Routes:
 *   GET  /                -> the interactive visualizer (single-page app)
 *   POST /api/simulate    -> run the continuous-batching paging simulation
 *   GET  /api/verify      -> paged-vs-dense attention equivalence check
 *   POST /api/generate    -> REAL text generation via Workers AI (free GPU tier)
 *
 * Workers AI runs Cloudflare's own hosted models on GPUs (10,000 free
 * Neurons/day). PagedAttention is exactly the KV-cache technique that makes
 * this kind of serverless LLM serving memory-efficient; the /api/simulate and
 * /api/verify routes reproduce that machinery in TypeScript at the edge.
 */
import { simulate, verifyAttention, type SimConfig } from './paged';
import { INDEX_HTML } from './ui';

export interface Env {
  AI?: { run: (model: string, input: unknown) => Promise<unknown> };
}

const DEFAULT_MODEL = '@cf/meta/llama-3.1-8b-instruct';

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'content-type': 'application/json; charset=utf-8' },
  });
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);

    if (request.method === 'GET' && url.pathname === '/') {
      return new Response(INDEX_HTML, {
        headers: { 'content-type': 'text/html; charset=utf-8' },
      });
    }

    if (request.method === 'POST' && url.pathname === '/api/simulate') {
      let body: Partial<SimConfig> = {};
      try {
        body = await request.json();
      } catch {
        /* use defaults */
      }
      const cfg: SimConfig = {
        numRequests: clamp(body.numRequests ?? 48, 1, 400),
        gpuBlocks: clamp(body.gpuBlocks ?? 96, 8, 512),
        blockSize: clamp(body.blockSize ?? 8, 1, 64),
        maxContext: clamp(body.maxContext ?? 256, 16, 2048),
        seed: (body.seed ?? 0) >>> 0,
      };
      try {
        return json(simulate(cfg));
      } catch (e) {
        return json({ error: String(e) }, 500);
      }
    }

    if (request.method === 'GET' && url.pathname === '/api/verify') {
      return json(verifyAttention());
    }

    if (request.method === 'POST' && url.pathname === '/api/generate') {
      if (!env.AI) {
        return json(
          {
            error:
              'Workers AI binding not available. Deploy with the [ai] binding, ' +
              'or run `wrangler dev` (Workers AI works in dev but bills against your account).',
          },
          503,
        );
      }
      let prompt = 'Explain PagedAttention in two sentences.';
      let model = DEFAULT_MODEL;
      let maxTokens = 256;
      try {
        const body = (await request.json()) as { prompt?: string; model?: string; maxTokens?: number };
        if (body.prompt) prompt = body.prompt.slice(0, 4000);
        if (body.model) model = body.model;
        if (body.maxTokens) maxTokens = clamp(body.maxTokens, 16, 512);
      } catch {
        /* use defaults */
      }
      try {
        const t0 = Date.now();
        const result = (await env.AI.run(model, {
          messages: [
            { role: 'system', content: 'You are a concise, accurate systems engineer.' },
            { role: 'user', content: prompt },
          ],
          max_tokens: maxTokens,
        })) as { response?: string };
        return json({
          model,
          prompt,
          response: result.response ?? JSON.stringify(result),
          latency_ms: Date.now() - t0,
        });
      } catch (e) {
        return json({ error: String(e), model }, 500);
      }
    }

    return new Response('Not found', { status: 404 });
  },
};

function clamp(x: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, Math.floor(x)));
}
