"""Torch LLMEngine — reuses the core scheduler/paging, runs numerics on GPU.

The scheduler, block-space manager, and sequence bookkeeping are imported
unchanged from the pure-Python core (``pagedattn/``); only the KV cache, the
attention kernel, and the model forward run in PyTorch on the selected device.
That is what lets the *same* PagedAttention serving stack run on a real GPU.
"""
from __future__ import annotations

import torch

from pagedattn.config import EngineConfig
from pagedattn.scheduler import Scheduler
from pagedattn.sequence import Sequence, SequenceGroup, SequenceStatus
from pagedattn.engine import RequestOutput  # plain dataclass, reuse it

from .kv_cache_torch import TorchKVCachePool
from .model_torch import GPTTorch, SeqForwardMeta
from .sampler_torch import sample
from pagedattn.sampler import SamplingParams


class TorchLLMEngine:
    def __init__(self, config: EngineConfig | None = None, model: GPTTorch | None = None,
                 device: str | None = None) -> None:
        self.config = config or EngineConfig()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = (model or GPTTorch(self.config.model)).to(self.device).eval()
        self.scheduler = Scheduler(self.config.scheduler, self.config.cache)

        m, c = self.config.model, self.config.cache
        pool_args = dict(num_layers=m.num_layers, block_size=c.block_size,
                         num_kv_heads=m.num_kv_heads, head_dim=m.head_dim, device=self.device)
        self.gpu_cache = TorchKVCachePool(num_blocks=c.num_gpu_blocks, **pool_args)
        self.cpu_cache = TorchKVCachePool(num_blocks=c.num_cpu_blocks,
                                          **{**pool_args, "device": "cpu"})
        self.block_size = c.block_size
        self._params: dict[int, SamplingParams] = {}
        self._gen: dict[int, torch.Generator | None] = {}
        self._stop: dict[int, set[int]] = {}
        self._req_counter = 0

    def add_request(self, prompt_token_ids: list[int], params: SamplingParams | None = None,
                    request_id: str | None = None, arrival_time: float = 0.0,
                    eos_token_id: int | None = None) -> str:
        params = params or SamplingParams()
        request_id = request_id or f"req-{self._req_counter}"
        self._req_counter += 1
        seq = Sequence(prompt_token_ids, self.block_size, eos_token_id=eos_token_id,
                       max_tokens=params.max_tokens)
        group = SequenceGroup([seq], arrival_time=arrival_time, request_id=request_id)
        gen = None
        if params.seed is not None:
            gen = torch.Generator(device=self.device).manual_seed(params.seed)
        self._params[seq.seq_id] = params
        self._gen[seq.seq_id] = gen
        self._stop[seq.seq_id] = set(params.stop_token_ids)
        self.scheduler.add_seq_group(group)
        return request_id

    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished()

    @torch.no_grad()
    def step(self) -> list[RequestOutput]:
        sched = self.scheduler.schedule()
        if sched.is_empty():
            return []

        if sched.blocks_to_swap_in:
            self.cpu_cache.swap_to(self.gpu_cache, sched.blocks_to_swap_in)
        if sched.blocks_to_swap_out:
            self.gpu_cache.swap_to(self.cpu_cache, sched.blocks_to_swap_out)
        for src, dst in sched.blocks_to_copy:
            self.gpu_cache.copy_block(src, dst)

        input_ids, positions, slot_mapping, metas, order = self._build_inputs(sched)
        logits = self.model.forward(
            self.gpu_cache,
            torch.tensor(input_ids, device=self.device, dtype=torch.long),
            torch.tensor(positions, device=self.device, dtype=torch.long),
            slot_mapping, metas,
        )

        finished: list[RequestOutput] = []
        for i, (_group, seq) in enumerate(order):
            seq.num_computed_tokens = seq.get_len()
            if sched.is_prompt:
                self.scheduler.block_manager.mark_blocks_computed(seq)
            token = sample(logits[i], self._params[seq.seq_id], self._gen[seq.seq_id])
            seq.append_token_id(token)
            seq.maybe_stop(self._stop[seq.seq_id])

        for group in self.scheduler.free_finished():
            finished.append(self._make_output(group))
        return finished

    def _build_inputs(self, sched):
        input_ids, positions, slot_mapping = [], [], []
        metas, order = [], []
        for group in sched.scheduled:
            for seq in group.get_seqs(SequenceStatus.RUNNING):
                end = seq.get_len()
                start = seq.num_computed_tokens if sched.is_prompt else end - 1
                tokens = seq.get_token_ids()
                block_table = self.scheduler.block_manager.get_block_table(seq)
                for p in range(start, end):
                    input_ids.append(tokens[p]); positions.append(p)
                    slot_mapping.append((block_table[p // self.block_size], p % self.block_size))
                metas.append(SeqForwardMeta(q_len=end - start, context_len=end, block_table=block_table))
                order.append((group, seq))
        return input_ids, positions, slot_mapping, metas, order

    def _make_output(self, group: SequenceGroup) -> RequestOutput:
        seq = group.get_seqs()[0]
        reason = "stop" if seq.status == SequenceStatus.FINISHED_STOPPED else (
            "length" if seq.status == SequenceStatus.FINISHED_LENGTH else None)
        return RequestOutput(group.request_id, list(seq.prompt_token_ids),
                             list(seq.output_token_ids), True, reason)

    def generate(self, prompts: list[list[int]], params: SamplingParams | None = None,
                 eos_token_id: int | None = None) -> list[RequestOutput]:
        ids = [self.add_request(p, params, eos_token_id=eos_token_id) for p in prompts]
        collected: dict[str, RequestOutput] = {}
        while self.has_unfinished():
            for out in self.step():
                collected[out.request_id] = out
        return [collected[i] for i in ids]
