"""Incremental detokenization for streaming.

Decoding one token at a time (`tokenizer.decode([tok])`) is wrong for byte-level BPE
tokenizers such as Qwen's: a Hindi, Telugu or emoji character is often split across
several tokens, and each fragment decodes to U+FFFD. Word-boundary spacing can also
differ from decoding the sequence as a whole.

This keeps a small window of recent ids, decodes the window, and emits only the text
that has become stable: the same prefix-offset / read-offset scheme vLLM uses, so the
cost per token stays O(window), not O(sequence length).
"""
from __future__ import annotations


class IncrementalDecoder:
    def __init__(self, tokenizer, skip_special_tokens: bool = True) -> None:
        self.tok = tokenizer
        self.skip = skip_special_tokens
        self.ids: list[int] = []
        self.prefix_offset = 0   # start of the window we re-decode
        self.read_offset = 0     # ids before this have already been emitted

    def _decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=self.skip)

    def push(self, token_id: int) -> str:
        """Add one token; return the newly stable text (possibly empty)."""
        self.ids.append(token_id)
        prefix = self._decode(self.ids[self.prefix_offset:self.read_offset])
        text = self._decode(self.ids[self.prefix_offset:])
        if len(text) > len(prefix) and not text.endswith("�"):
            self.prefix_offset = self.read_offset
            self.read_offset = len(self.ids)
            return text[len(prefix):]
        return ""   # incomplete multi-byte character: wait for the next token

    def flush(self) -> str:
        """Whatever is still held back when the sequence ends."""
        prefix = self._decode(self.ids[self.prefix_offset:self.read_offset])
        text = self._decode(self.ids[self.prefix_offset:])
        self.prefix_offset = self.read_offset = len(self.ids)
        return text[len(prefix):]
