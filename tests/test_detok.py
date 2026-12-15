"""Streaming detokenization with a byte-level tokenizer, where non-ASCII characters
span several tokens (as with Qwen's BPE)."""
from tinyserve.detok import IncrementalDecoder


class ByteTokenizer:
    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids, skip_special_tokens=True):
        return bytes(ids).decode("utf-8", errors="replace")


TEXT = "नमस्ते, తెలుగు 👋 hello"


def test_per_token_decode_is_broken_for_multibyte():
    tok = ByteTokenizer()
    naive = "".join(tok.decode([i]) for i in tok.encode(TEXT))
    assert "�" in naive and naive != TEXT   # the bug the decoder exists to avoid


def test_incremental_decoder_reconstructs_text_exactly():
    tok = ByteTokenizer()
    dec = IncrementalDecoder(tok)
    pieces = [dec.push(i) for i in tok.encode(TEXT)]
    pieces.append(dec.flush())
    assert "".join(pieces) == TEXT
    assert not any("�" in p for p in pieces)


def test_flush_releases_a_dangling_partial_character():
    tok = ByteTokenizer()
    dec = IncrementalDecoder(tok)
    ids = tok.encode("ok👋")[:-1]          # generation stopped mid-emoji
    out = "".join(dec.push(i) for i in ids)
    assert out == "ok"
    assert dec.flush().endswith("�")   # surfaced at the end, never silently dropped
