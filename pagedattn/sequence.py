"""Sequence state: the unit the scheduler and KV-cache manager track."""
from __future__ import annotations

from enum import Enum
from itertools import count

from .block import LogicalTokenBlock


class SequenceStatus(Enum):
    WAITING = "waiting"        # admitted, prompt not yet processed
    RUNNING = "running"        # actively generating
    SWAPPED = "swapped"        # preempted, KV parked on CPU tier
    FINISHED_STOPPED = "finished_stopped"   # hit EOS / stop token
    FINISHED_LENGTH = "finished_length"     # hit max length

    @staticmethod
    def is_finished(status: "SequenceStatus") -> bool:
        return status in (SequenceStatus.FINISHED_STOPPED, SequenceStatus.FINISHED_LENGTH)


_seq_counter = count()


class Sequence:
    """A single generation stream and its logical KV layout.

    The sequence owns *logical* blocks (token ids paged into fixed-size
    chunks). The :class:`BlockSpaceManager` owns the mapping from these
    logical blocks to *physical* blocks.
    """

    def __init__(self, prompt_token_ids: list[int], block_size: int, eos_token_id: int | None = None,
                 max_tokens: int = 64, seq_id: int | None = None) -> None:
        self.seq_id = seq_id if seq_id is not None else next(_seq_counter)
        self.block_size = block_size
        self.eos_token_id = eos_token_id
        self.max_tokens = max_tokens

        self.prompt_token_ids = list(prompt_token_ids)
        self.output_token_ids: list[int] = []
        self.status = SequenceStatus.WAITING

        # Number of prompt tokens already written into the KV cache. Used so a
        # sequence preempted-by-recompute can re-prefill without re-emitting
        # the tokens it already produced.
        self.num_computed_tokens = 0

        self.logical_blocks: list[LogicalTokenBlock] = []
        self._append_logical(self.prompt_token_ids)

    # -- token bookkeeping ----------------------------------------------------
    def _append_logical(self, token_ids: list[int]) -> None:
        cursor = 0
        while cursor < len(token_ids):
            if not self.logical_blocks or self.logical_blocks[-1].is_full():
                self.logical_blocks.append(
                    LogicalTokenBlock(len(self.logical_blocks), self.block_size)
                )
            last = self.logical_blocks[-1]
            take = min(last.num_empty_slots(), len(token_ids) - cursor)
            last.append_tokens(token_ids[cursor:cursor + take])
            cursor += take

    def append_token_id(self, token_id: int) -> None:
        self.output_token_ids.append(token_id)
        self._append_logical([token_id])

    def get_token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.output_token_ids

    def get_len(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    def get_prompt_len(self) -> int:
        return len(self.prompt_token_ids)

    def get_output_len(self) -> int:
        return len(self.output_token_ids)

    def get_last_token_id(self) -> int:
        if self.output_token_ids:
            return self.output_token_ids[-1]
        return self.prompt_token_ids[-1]

    def num_logical_blocks(self) -> int:
        return len(self.logical_blocks)

    def is_finished(self) -> bool:
        return SequenceStatus.is_finished(self.status)

    def reset_for_recompute(self) -> None:
        """Forget cached KV; tokens already produced are kept and re-prefilled."""
        self.num_computed_tokens = 0

    def maybe_stop(self, stop_token_ids: set[int]) -> None:
        last = self.get_last_token_id()
        if (self.eos_token_id is not None and last == self.eos_token_id) or last in stop_token_ids:
            self.status = SequenceStatus.FINISHED_STOPPED
        elif self.get_output_len() >= self.max_tokens:
            self.status = SequenceStatus.FINISHED_LENGTH

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"Sequence(id={self.seq_id}, status={self.status.value}, "
            f"len={self.get_len()}, computed={self.num_computed_tokens})"
        )


_group_counter = count()


class SequenceGroup:
    """A request: one prompt that may fan out into several sequences.

    Multiple sequences in a group share the prompt's KV blocks (prefix
    sharing) via copy-on-write. With a single sequence this is just a
    normal request.
    """

    def __init__(self, seqs: list[Sequence], arrival_time: float = 0.0, request_id: str | None = None) -> None:
        self.request_id = request_id if request_id is not None else f"req-{next(_group_counter)}"
        self.seqs = {s.seq_id: s for s in seqs}
        self.arrival_time = arrival_time
        # Timing instrumentation for benchmarks.
        self.first_token_time: float | None = None
        self.finish_time: float | None = None

    def get_seqs(self, status: SequenceStatus | None = None) -> list[Sequence]:
        if status is None:
            return list(self.seqs.values())
        return [s for s in self.seqs.values() if s.status == status]

    def is_finished(self) -> bool:
        return all(s.is_finished() for s in self.seqs.values())

    def num_seqs(self, status: SequenceStatus | None = None) -> int:
        return len(self.get_seqs(status))
