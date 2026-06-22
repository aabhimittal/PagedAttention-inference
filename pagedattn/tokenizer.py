"""A dependency-free byte-level tokenizer.

Not a BPE model — it maps each UTF-8 byte to an id in ``[0, 256)``. That is
enough to drive the engine on real text end-to-end without any network
access or external tokenizer files, while keeping a ``vocab_size`` of 256.
"""
from __future__ import annotations


class ByteTokenizer:
    vocab_size = 256
    eos_token_id = 0   # reserve byte 0 as a synthetic end-of-sequence marker

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int]) -> str:
        return bytes(t for t in token_ids if 0 <= t < 256).decode("utf-8", errors="replace")
