"""LLMEngine: glue between the scheduler, the paged KV cache, and the model.

The public surface mirrors a production serving engine:

    engine = LLMEngine(EngineConfig(...))
    engine.add_request(prompt_token_ids, SamplingParams(...))
    while engine.has_unfinished():
        outputs = engine.step()

``generate`` is a convenience wrapper that drives the loop to completion.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import EngineConfig
from .kv_cache import KVCachePool
from .model import GPT, SeqForwardMeta
from .sampler import SamplingParams, sample
from .scheduler import Scheduler
from .sequence import Sequence, SequenceGroup, SequenceStatus


@dataclass
class RequestOutput:
    request_id: str
    prompt_token_ids: list[int]
    output_token_ids: list[int] = field(default_factory=list)
    finished: bool = False
    finish_reason: str | None = None


class LLMEngine:
    def __init__(self, config: EngineConfig | None = None, model: GPT | None = None) -> None:
        self.config = config or EngineConfig()
        self.model = model or GPT(self.config.model)
        self.scheduler = Scheduler(self.config.scheduler, self.config.cache)

        m, c = self.config.model, self.config.cache
        pool_args = dict(num_layers=m.num_layers, block_size=c.block_size,
                         num_kv_heads=m.num_kv_heads, head_dim=m.head_dim)
        self.gpu_cache = KVCachePool(num_blocks=c.num_gpu_blocks, **pool_args)
        self.cpu_cache = KVCachePool(num_blocks=c.num_cpu_blocks, **pool_args)

        self.block_size = c.block_size
        self._params: dict[int, SamplingParams] = {}
        self._rng: dict[int, np.random.Generator] = {}
        self._stop: dict[int, set[int]] = {}
        self._req_counter = 0

    # -- request intake -------------------------------------------------------
    def add_request(self, prompt_token_ids: list[int], params: SamplingParams | None = None,
                    request_id: str | None = None, arrival_time: float = 0.0,
                    eos_token_id: int | None = None) -> str:
        params = params or SamplingParams()
        request_id = request_id or f"req-{self._req_counter}"
        self._req_counter += 1
        seq = Sequence(prompt_token_ids, self.block_size, eos_token_id=eos_token_id,
                       max_tokens=params.max_tokens)
        group = SequenceGroup([seq], arrival_time=arrival_time, request_id=request_id)
        self._params[seq.seq_id] = params
        self._rng[seq.seq_id] = np.random.default_rng(params.seed)
        self._stop[seq.seq_id] = set(params.stop_token_ids)
        self.scheduler.add_seq_group(group)
        return request_id

    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished()

    # -- one scheduler step ---------------------------------------------------
    def step(self) -> list[RequestOutput]:
        sched = self.scheduler.schedule()
        if sched.is_empty():
            return []

        # Realise the scheduler's memory operations on the physical caches.
        if sched.blocks_to_swap_in:
            self.cpu_cache.swap_to(self.gpu_cache, sched.blocks_to_swap_in)
        if sched.blocks_to_swap_out:
            self.gpu_cache.swap_to(self.cpu_cache, sched.blocks_to_swap_out)
        for src, dst in sched.blocks_to_copy:
            self.gpu_cache.copy_block(src, dst)

        input_ids, positions, slot_mapping, metas, order = self._build_inputs(sched)
        logits = self.model.forward(self.gpu_cache, np.asarray(input_ids, dtype=np.int64),
                                    np.asarray(positions, dtype=np.int64), slot_mapping, metas)

        finished: list[RequestOutput] = []
        for i, (group, seq) in enumerate(order):
            seq.num_computed_tokens = seq.get_len()
            if sched.is_prompt:
                self.scheduler.block_manager.mark_blocks_computed(seq)
            token = sample(logits[i], self._params[seq.seq_id], self._rng[seq.seq_id])
            seq.append_token_id(token)
            seq.maybe_stop(self._stop[seq.seq_id])

        for group in self.scheduler.free_finished():
            finished.append(self._make_output(group, finished=True))
        return finished

    def _build_inputs(self, sched):
        input_ids: list[int] = []
        positions: list[int] = []
        slot_mapping: list[tuple[int, int]] = []
        metas: list[SeqForwardMeta] = []
        order: list[tuple[SequenceGroup, Sequence]] = []
        for group in sched.scheduled:
            for seq in group.get_seqs(SequenceStatus.RUNNING):
                end = seq.get_len()
                start = seq.num_computed_tokens if sched.is_prompt else end - 1
                tokens = seq.get_token_ids()
                block_table = self.scheduler.block_manager.get_block_table(seq)
                for p in range(start, end):
                    input_ids.append(tokens[p])
                    positions.append(p)
                    slot_mapping.append((block_table[p // self.block_size], p % self.block_size))
                metas.append(SeqForwardMeta(q_len=end - start, context_len=end, block_table=block_table))
                order.append((group, seq))
        return input_ids, positions, slot_mapping, metas, order

    def _make_output(self, group: SequenceGroup, finished: bool) -> RequestOutput:
        seq = group.get_seqs()[0]
        reason = None
        if seq.status == SequenceStatus.FINISHED_STOPPED:
            reason = "stop"
        elif seq.status == SequenceStatus.FINISHED_LENGTH:
            reason = "length"
        return RequestOutput(group.request_id, list(seq.prompt_token_ids),
                             list(seq.output_token_ids), finished, reason)

    # -- convenience ----------------------------------------------------------
    def generate(self, prompts: list[list[int]], params: SamplingParams | None = None,
                 eos_token_id: int | None = None) -> list[RequestOutput]:
        ids = [self.add_request(p, params, eos_token_id=eos_token_id) for p in prompts]
        collected: dict[str, RequestOutput] = {}
        while self.has_unfinished():
            for out in self.step():
                collected[out.request_id] = out
        return [collected[i] for i in ids]
