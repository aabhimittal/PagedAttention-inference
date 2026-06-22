"""Continuous-batching scheduler with preemption.

Implements the core vLLM scheduling policy in miniature:

* FCFS admission of waiting requests (prefill), bounded by a token budget
  and a max-concurrency limit;
* per-step decode of all running sequences;
* preemption when the KV cache is exhausted, either by **recompute** (drop
  KV, re-prefill later) or by **swap** (park KV on the CPU tier);
* swap-in of previously swapped requests when memory frees up.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .block_manager import AllocStatus, BlockSpaceManager
from .config import CacheConfig, SchedulerConfig
from .sequence import SequenceGroup, SequenceStatus


@dataclass
class SchedulerOutputs:
    scheduled: list[SequenceGroup] = field(default_factory=list)
    is_prompt: bool = False
    blocks_to_swap_in: dict[int, int] = field(default_factory=dict)
    blocks_to_swap_out: dict[int, int] = field(default_factory=dict)
    blocks_to_copy: list[tuple[int, int]] = field(default_factory=list)
    ignored: list[SequenceGroup] = field(default_factory=list)
    preempted: list[SequenceGroup] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not self.scheduled


class Scheduler:
    def __init__(self, scheduler_config: SchedulerConfig, cache_config: CacheConfig) -> None:
        self.config = scheduler_config
        self.block_manager = BlockSpaceManager(cache_config)
        self.waiting: deque[SequenceGroup] = deque()
        self.running: deque[SequenceGroup] = deque()
        self.swapped: deque[SequenceGroup] = deque()

    # -- queue management -----------------------------------------------------
    def add_seq_group(self, seq_group: SequenceGroup) -> None:
        self.waiting.append(seq_group)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running or self.swapped)

    def num_unfinished(self) -> int:
        return len(self.waiting) + len(self.running) + len(self.swapped)

    # -- main entry point -----------------------------------------------------
    def schedule(self) -> SchedulerOutputs:
        out = SchedulerOutputs()

        # PREFILL phase (only when nothing is swapped, to bound peak memory).
        if not self.swapped:
            if self._schedule_prefills(out):
                out.is_prompt = True
                return out

        # DECODE phase.
        self._schedule_swap_in(out)
        self._schedule_decodes(out)
        out.is_prompt = False
        return out

    # -- prefill --------------------------------------------------------------
    def _schedule_prefills(self, out: SchedulerOutputs) -> bool:
        num_batched_tokens = 0
        num_curr_seqs = sum(g.num_seqs(SequenceStatus.RUNNING) for g in self.running)
        scheduled: list[SequenceGroup] = []

        while self.waiting:
            group = self.waiting[0]
            status = self.block_manager.can_allocate(group)
            if status == AllocStatus.NEVER:
                # Prompt can never fit; drop it.
                self.waiting.popleft()
                for seq in group.get_seqs():
                    seq.status = SequenceStatus.FINISHED_LENGTH
                out.ignored.append(group)
                continue

            seq = group.get_seqs(SequenceStatus.WAITING)[0]
            num_prompt_tokens = seq.get_len() - seq.num_computed_tokens
            if scheduled and num_batched_tokens + num_prompt_tokens > self.config.max_num_batched_tokens:
                break
            if status == AllocStatus.LATER:
                break
            if num_curr_seqs + group.num_seqs() > self.config.max_num_seqs:
                break

            self.waiting.popleft()
            self.block_manager.allocate(group)
            for s in group.get_seqs(SequenceStatus.WAITING):
                s.status = SequenceStatus.RUNNING
            self.running.append(group)
            scheduled.append(group)
            num_batched_tokens += num_prompt_tokens
            num_curr_seqs += group.num_seqs()

        out.scheduled = scheduled
        return bool(scheduled)

    # -- swap-in --------------------------------------------------------------
    def _schedule_swap_in(self, out: SchedulerOutputs) -> None:
        while self.swapped:
            group = self.swapped[0]
            if not self.block_manager.can_swap_in(group):
                break
            self.swapped.popleft()
            out.blocks_to_swap_in.update(self.block_manager.swap_in(group))
            self.running.append(group)

    # -- decode with preemption ----------------------------------------------
    def _schedule_decodes(self, out: SchedulerOutputs) -> None:
        # FCFS order; preempt the most-recently-arrived group under pressure.
        queue = deque(self.running)
        self.running = deque()
        scheduled: list[SequenceGroup] = []

        while queue:
            group = queue.popleft()
            while not self.block_manager.can_append_slot(group):
                if queue:
                    victim = queue.pop()
                    self._preempt(victim, out)
                else:
                    self._preempt(group, out)
                    group = None
                    break
            if group is None:
                continue
            for seq in group.get_seqs(SequenceStatus.RUNNING):
                cow = self.block_manager.append_slots(seq)
                if cow is not None:
                    out.blocks_to_copy.append(cow)
            self.running.append(group)
            scheduled.append(group)

        out.scheduled.extend(scheduled)

    def _preempt(self, group: SequenceGroup, out: SchedulerOutputs) -> None:
        out.preempted.append(group)
        if self.config.preemption_mode == "swap" and self.block_manager.can_swap_in(group):
            out.blocks_to_swap_out.update(self.block_manager.swap_out(group))
            self.swapped.append(group)
        else:
            # Recompute: drop KV, re-prefill from the front of the queue later.
            for seq in group.get_seqs(SequenceStatus.RUNNING):
                self.block_manager.free(seq)
                seq.status = SequenceStatus.WAITING
                seq.reset_for_recompute()
            self.waiting.appendleft(group)

    # -- completion -----------------------------------------------------------
    def free_finished(self) -> list[SequenceGroup]:
        finished: list[SequenceGroup] = []
        still_running: deque[SequenceGroup] = deque()
        for group in self.running:
            if group.is_finished():
                for seq in group.get_seqs():
                    self.block_manager.free(seq)
                finished.append(group)
            else:
                still_running.append(group)
        self.running = still_running
        return finished
