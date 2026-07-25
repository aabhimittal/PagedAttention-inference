/**
 * TypeScript port of the PagedAttention serving core (block allocator, block
 * tables, copy-on-write, and a continuous-batching scheduler with
 * preemption-by-recompute), plus a tiny numeric paged-vs-dense attention check.
 *
 * This runs at the edge inside a Cloudflare Worker (CPU-only V8 isolate). It is
 * a faithful, compact mirror of the NumPy engine in `pagedattn/`, used to drive
 * the interactive visualizer and to demonstrate that the paging accounting and
 * the attention kernel are correct even in the browser/edge runtime.
 */

// ---- deterministic RNG (mulberry32) ---------------------------------------
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rand: () => number): number {
  // Box–Muller
  let u = 0, v = 0;
  while (u === 0) u = rand();
  while (v === 0) v = rand();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function lognormal(rand: () => number, mean: number, sigma: number): number {
  return Math.exp(mean + sigma * randn(rand));
}

// ---- block allocator (ref-counted, COW-capable) ---------------------------
class BlockAllocator {
  private freeList: number[] = [];
  private ref = new Map<number, number>();
  constructor(public numBlocks: number) {
    for (let i = numBlocks - 1; i >= 0; i--) this.freeList.push(i);
  }
  allocate(): number {
    const b = this.freeList.pop();
    if (b === undefined) throw new Error('OOM');
    this.ref.set(b, 1);
    return b;
  }
  fork(b: number): number {
    this.ref.set(b, (this.ref.get(b) || 0) + 1);
    return b;
  }
  free(b: number): void {
    const r = (this.ref.get(b) || 0) - 1;
    if (r <= 0) {
      this.ref.delete(b);
      this.freeList.push(b);
    } else {
      this.ref.set(b, r);
    }
  }
  refCount(b: number): number {
    return this.ref.get(b) || 0;
  }
  numFree(): number {
    return this.freeList.length;
  }
}

// ---- sequence -------------------------------------------------------------
export type SeqStatus = 'waiting' | 'running' | 'finished';

export class Seq {
  gen = 0;
  status: SeqStatus = 'waiting';
  numComputed = 0;
  constructor(
    public id: number,
    public promptLen: number,
    public maxTokens: number,
    public blockSize: number,
    public arrivalStep: number,
  ) {}
  len(): number {
    return this.promptLen + this.gen;
  }
  numLogicalBlocks(): number {
    return Math.max(1, Math.ceil(this.len() / this.blockSize));
  }
  finished(): boolean {
    return this.gen >= this.maxTokens;
  }
}

// ---- block-space manager --------------------------------------------------
class BlockManager {
  allocator: BlockAllocator;
  tables = new Map<number, number[]>();
  constructor(public numBlocks: number, public blockSize: number) {
    this.allocator = new BlockAllocator(numBlocks);
  }
  canAllocate(seq: Seq): boolean {
    return this.allocator.numFree() >= seq.numLogicalBlocks();
  }
  allocate(seq: Seq): void {
    const table: number[] = [];
    for (let i = 0; i < seq.numLogicalBlocks(); i++) table.push(this.allocator.allocate());
    this.tables.set(seq.id, table);
  }
  canAppendSlot(): boolean {
    return this.allocator.numFree() >= 1;
  }
  appendSlot(seq: Seq): [number, number] | null {
    const table = this.tables.get(seq.id)!;
    if (table.length < seq.numLogicalBlocks()) {
      table.push(this.allocator.allocate());
      return null;
    }
    const last = table[table.length - 1];
    if (this.allocator.refCount(last) === 1) return null;
    // copy-on-write
    const nb = this.allocator.allocate();
    table[table.length - 1] = nb;
    this.allocator.free(last);
    return [last, nb];
  }
  free(seq: Seq): void {
    const table = this.tables.get(seq.id);
    if (!table) return;
    for (const b of table) this.allocator.free(b);
    this.tables.delete(seq.id);
  }
  usedBlocks(): number {
    return this.numBlocks - this.allocator.numFree();
  }
  ownersSnapshot(): number[] {
    const owners = new Array<number>(this.numBlocks).fill(-1);
    for (const [id, table] of this.tables) for (const b of table) owners[b] = id;
    return owners;
  }
}

// ---- scheduler ------------------------------------------------------------
export interface SimConfig {
  numRequests: number;
  gpuBlocks: number;
  blockSize: number;
  maxContext: number;
  seed: number;
}

export interface StepStat {
  t: number;
  running: number;
  waiting: number;
  finished: number;
  usedBlocks: number;
  totalBlocks: number;
  occupancy: number;
  preemptedThisStep: number;
  phase: 'prefill' | 'decode' | 'idle';
  owners: number[];
}

export interface SimResult {
  steps: StepStat[];
  summary: {
    numRequests: number;
    totalSteps: number;
    totalPreemptions: number;
    blockSize: number;
    totalBlocks: number;
    peakPagedSlots: number;
    peakNaiveSlots: number;
    peakUtilization: number;
    memorySavings: number;
  };
}

function sampleTrace(cfg: SimConfig): Seq[] {
  const rand = mulberry32(cfg.seed);
  const seqs: Seq[] = [];
  let arrival = 0;
  for (let i = 0; i < cfg.numRequests; i++) {
    const promptLen = Math.min(cfg.maxContext - 8, Math.max(2, Math.round(lognormal(rand, 2.4, 0.7))));
    const outLen = Math.min(cfg.maxContext - promptLen, Math.max(2, Math.round(lognormal(rand, 2.2, 0.8))));
    // Poisson-ish arrivals mapped to discrete steps.
    arrival += -Math.log(1 - rand()) * 0.7;
    seqs.push(new Seq(i, promptLen, outLen, cfg.blockSize, Math.floor(arrival)));
  }
  return seqs;
}

export function simulate(cfg: SimConfig): SimResult {
  const bm = new BlockManager(cfg.gpuBlocks, cfg.blockSize);
  const all = sampleTrace(cfg);
  const byArrival = [...all].sort((a, b) => a.arrivalStep - b.arrivalStep);
  let arrivalCursor = 0;

  const waiting: Seq[] = [];
  let running: Seq[] = [];
  const steps: StepStat[] = [];

  let t = 0;
  let totalPreemptions = 0;
  let finishedCount = 0;
  let peakPaged = 0;
  let peakNaive = 0;
  const maxSteps = 100000;

  const anyLeft = () =>
    arrivalCursor < byArrival.length || waiting.length > 0 || running.length > 0;

  while (anyLeft() && t < maxSteps) {
    // admit arrivals for this step
    while (arrivalCursor < byArrival.length && byArrival[arrivalCursor].arrivalStep <= t) {
      waiting.push(byArrival[arrivalCursor]);
      arrivalCursor++;
    }

    let phase: 'prefill' | 'decode' | 'idle' = 'idle';
    let preemptedThisStep = 0;

    // PREFILL: admit waiting requests FCFS while blocks allow.
    const admitted: Seq[] = [];
    while (waiting.length > 0 && bm.canAllocate(waiting[0])) {
      const seq = waiting.shift()!;
      bm.allocate(seq);
      seq.status = 'running';
      seq.numComputed = seq.len();
      admitted.push(seq);
    }
    if (admitted.length > 0) {
      phase = 'prefill';
      // Prefill produces the first generated token for each admitted seq.
      for (const seq of admitted) seq.gen += 1;
      running.push(...admitted);
    } else if (running.length > 0) {
      // DECODE: grow every running sequence by one token, preempting under pressure.
      phase = 'decode';
      const queue = [...running];
      running = [];
      while (queue.length > 0) {
        const seq = queue.shift()!;
        let dropped = false;
        while (!bm.canAppendSlot()) {
          if (queue.length > 0) {
            const victim = queue.pop()!;
            bm.free(victim);
            victim.status = 'waiting';
            victim.gen = 0; // recompute from scratch later
            victim.numComputed = 0;
            waiting.unshift(victim);
            totalPreemptions++;
            preemptedThisStep++;
          } else {
            bm.free(seq);
            seq.status = 'waiting';
            seq.gen = 0;
            seq.numComputed = 0;
            waiting.unshift(seq);
            totalPreemptions++;
            preemptedThisStep++;
            dropped = true;
            break;
          }
        }
        if (dropped) continue;
        bm.appendSlot(seq);
        seq.gen += 1;
        seq.numComputed = seq.len();
        running.push(seq);
      }
    }

    // Retire finished sequences.
    const stillRunning: Seq[] = [];
    for (const seq of running) {
      if (seq.finished()) {
        bm.free(seq);
        seq.status = 'finished';
        finishedCount++;
      } else {
        stillRunning.push(seq);
      }
    }
    running = stillRunning;

    const usedBlocks = bm.usedBlocks();
    peakPaged = Math.max(peakPaged, usedBlocks * cfg.blockSize);
    peakNaive = Math.max(peakNaive, running.length * cfg.maxContext);

    steps.push({
      t,
      running: running.length,
      waiting: waiting.length,
      finished: finishedCount,
      usedBlocks,
      totalBlocks: cfg.gpuBlocks,
      occupancy: usedBlocks / cfg.gpuBlocks,
      preemptedThisStep,
      phase,
      owners: bm.ownersSnapshot(),
    });
    t++;
  }

  return {
    steps,
    summary: {
      numRequests: cfg.numRequests,
      totalSteps: t,
      totalPreemptions,
      blockSize: cfg.blockSize,
      totalBlocks: cfg.gpuBlocks,
      peakPagedSlots: peakPaged,
      peakNaiveSlots: peakNaive,
      peakUtilization: peakPaged / (cfg.gpuBlocks * cfg.blockSize),
      memorySavings: peakPaged > 0 ? peakNaive / peakPaged : 0,
    },
  };
}

// ---- numeric paged-vs-dense attention equivalence -------------------------
// A tiny single-head causal attention, computed once contiguously (dense) and
// once by gathering K/V from a shuffled block table (paged). They must match.
export function verifyAttention(seed = 42): { maxAbsDiff: number; tokens: number; blockSize: number } {
  const rand = mulberry32(seed);
  const T = 21;
  const d = 8;
  const blockSize = 4;
  const scale = 1 / Math.sqrt(d);

  const q: number[][] = [];
  const k: number[][] = [];
  const v: number[][] = [];
  for (let i = 0; i < T; i++) {
    q.push(Array.from({ length: d }, () => randn(rand)));
    k.push(Array.from({ length: d }, () => randn(rand)));
    v.push(Array.from({ length: d }, () => randn(rand)));
  }

  // Paged physical store with a deliberately non-contiguous block table.
  const numBlocks = 16;
  const keyCache: number[][][] = Array.from({ length: numBlocks }, () =>
    Array.from({ length: blockSize }, () => new Array(d).fill(0)),
  );
  const valCache: number[][][] = Array.from({ length: numBlocks }, () =>
    Array.from({ length: blockSize }, () => new Array(d).fill(0)),
  );
  const blockTable = [9, 2, 14, 5, 11, 0];
  for (let p = 0; p < T; p++) {
    const bn = blockTable[Math.floor(p / blockSize)];
    const off = p % blockSize;
    keyCache[bn][off] = k[p];
    valCache[bn][off] = v[p];
  }

  const attend = (getK: (p: number) => number[], getV: (p: number) => number[]) => {
    const out: number[][] = [];
    for (let i = 0; i < T; i++) {
      const scores: number[] = [];
      let mx = -Infinity;
      for (let j = 0; j <= i; j++) {
        let s = 0;
        for (let x = 0; x < d; x++) s += q[i][x] * getK(j)[x];
        s *= scale;
        scores.push(s);
        if (s > mx) mx = s;
      }
      let denom = 0;
      for (let j = 0; j < scores.length; j++) {
        scores[j] = Math.exp(scores[j] - mx);
        denom += scores[j];
      }
      const o = new Array(d).fill(0);
      for (let j = 0; j <= i; j++) {
        const w = scores[j] / denom;
        const vv = getV(j);
        for (let x = 0; x < d; x++) o[x] += w * vv[x];
      }
      out.push(o);
    }
    return out;
  };

  const dense = attend((p) => k[p], (p) => v[p]);
  const paged = attend(
    (p) => keyCache[blockTable[Math.floor(p / blockSize)]][p % blockSize],
    (p) => valCache[blockTable[Math.floor(p / blockSize)]][p % blockSize],
  );

  let maxAbsDiff = 0;
  for (let i = 0; i < T; i++)
    for (let x = 0; x < d; x++) maxAbsDiff = Math.max(maxAbsDiff, Math.abs(dense[i][x] - paged[i][x]));

  return { maxAbsDiff, tokens: T, blockSize };
}
