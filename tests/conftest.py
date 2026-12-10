"""Shared fixtures: a tiny randomly initialised Qwen2 (no downloads) wired
into tinyserve through monkeypatched HF loaders."""
import sys
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import tinyserve.model_runner as mr
from tinyserve.config import EngineConfig
from tinyserve.engine import Engine

sys.path.insert(0, str(Path(__file__).parent))

VOCAB = 512
EOS = VOCAB - 1  # never produced in practice; keeps generation length fixed
MAX_TOKENS = 40
BLOCK = 4  # small blocks so every sequence spans many of them


def _tiny_model() -> Qwen2ForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=VOCAB, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=256, rope_theta=10000.0,
        eos_token_id=EOS, bos_token_id=0, tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    model.generation_config.eos_token_id = EOS
    return model


class StubTokenizer:
    """Maps characters to token ids; enough for engine and server tests."""
    eos_token_id = EOS

    def encode(self, text):
        return [1 + (ord(c) % (VOCAB - 2)) for c in text] or [1]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(97 + (i % 26)) for i in ids if not (skip_special_tokens and i == EOS))

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "".join(m["content"] for m in messages)


@pytest.fixture(scope="module")
def model():
    return _tiny_model()


def tiny_config(**overrides) -> EngineConfig:
    kw = dict(model_name="tiny-random-qwen2", device="cpu", dtype=torch.float32,
              block_size=BLOCK, num_blocks=256, max_model_len=256)
    kw.update(overrides)
    return EngineConfig(**kw)


@pytest.fixture()
def patch_loaders(model, monkeypatch):
    monkeypatch.setattr(mr.AutoTokenizer, "from_pretrained", lambda *a, **k: StubTokenizer())
    monkeypatch.setattr(mr.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: model)


@pytest.fixture()
def engine(patch_loaders):
    return Engine(tiny_config())


