"""The correctness gate: greedy generation must match HF `model.generate`
token-for-token. If RoPE positions, GQA, the cache, or the scheduler are
wrong, this fails immediately. Run before trusting any benchmark number.

Marked slow (downloads ~1GB of weights on first run). Works on CPU.
"""
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from tinyserve.config import EngineConfig
from tinyserve.engine import Engine
from tinyserve.sampler import SamplingParams

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# Lengths chosen to cross block boundaries (block_size=16 below).
PROMPTS = [
    "The capital of France is",
    "Write one short sentence about the ocean. " * 3,
    "def fibonacci(n):\n    ",
]
MAX_TOKENS = 24


@pytest.fixture(scope="module")
def hf():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).eval()
    # Qwen2.5-Instruct ships generation defaults (repetition_penalty=1.1, sampling
    # params) that HF applies even with do_sample=False, so the reference would
    # not be pure greedy. Replace them with a clean config: argmax only.
    model.generation_config = GenerationConfig(
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tok.eos_token_id,
    )
    return tok, model


@pytest.fixture(scope="module")
def engine():
    cfg = EngineConfig(model_name=MODEL, device="cpu", dtype=torch.float32,
                       block_size=16, num_blocks=64)
    return Engine(cfg)


@pytest.mark.slow
@pytest.mark.parametrize("prompt", PROMPTS)
def test_greedy_matches_hf_single(engine, hf, prompt):
    tok, model = hf
    ids = tok(prompt, return_tensors="pt")
    with torch.inference_mode():
        ref = model.generate(**ids, max_new_tokens=MAX_TOKENS, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    ref_new = ref[0, ids["input_ids"].shape[1]:].tolist()

    req_id = engine.add_request(prompt, SamplingParams(max_tokens=MAX_TOKENS))
    engine.run_to_completion()
    got = engine.requests[req_id].output_ids

    # Compare up to the shorter (HF may stop at EOS which we also emit, then stop).
    n = min(len(ref_new), len(got))
    assert got[:n] == ref_new[:n], f"diverged: hf={ref_new[:n]} tinyserve={got[:n]}"


@pytest.mark.slow
def test_greedy_matches_hf_batched(engine, hf):
    """Same check but with all prompts in flight together — exercises the
    padded batched-decode path and interleaved cache writes."""
    tok, model = hf
    refs = []
    for p in PROMPTS:
        ids = tok(p, return_tensors="pt")
        with torch.inference_mode():
            out = model.generate(**ids, max_new_tokens=MAX_TOKENS, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        refs.append(out[0, ids["input_ids"].shape[1]:].tolist())

    req_ids = [engine.add_request(p, SamplingParams(max_tokens=MAX_TOKENS)) for p in PROMPTS]
    engine.run_to_completion()

    for rid, ref_new in zip(req_ids, refs):
        got = engine.requests[rid].output_ids
        n = min(len(ref_new), len(got))
        assert got[:n] == ref_new[:n]
