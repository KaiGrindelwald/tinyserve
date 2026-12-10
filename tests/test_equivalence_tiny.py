"""Offline version of the equivalence gate: a randomly initialised, tiny
Qwen2 model (no download) must produce the same greedy tokens through
tinyserve's paged-KV + continuous-batching path as HF `generate`.

Runs in CI. Random weights give near-uniform logits, which makes this a
stricter check than a trained model: any numerical error in RoPE, GQA or
cache indexing flips the argmax quickly.
"""
import pytest
import torch

from conftest import EOS, MAX_TOKENS
from tinyserve.sampler import SamplingParams
from tinyserve.scheduler import Request

PROMPTS = [
    [5, 17, 99],                                  # shorter than one block
    list(range(10, 23)),                          # crosses block boundaries
    [7] * 4 + [300, 301, 302, 303, 42],           # exact multiple of block + tail
]


def _hf_greedy(model, ids):
    with torch.inference_mode():
        out = model.generate(torch.tensor([ids]), max_new_tokens=MAX_TOKENS, do_sample=False,
                             pad_token_id=EOS, attention_mask=torch.ones(1, len(ids), dtype=torch.long))
    return out[0, len(ids):].tolist()


def _submit(engine, ids):
    req = Request(req_id=len(engine.requests), prompt_ids=list(ids),
                  params=SamplingParams(max_tokens=MAX_TOKENS))
    engine.requests[req.req_id] = req
    engine.scheduler.add(req)
    return req.req_id


@pytest.mark.parametrize("ids", PROMPTS)
def test_single_matches_hf(engine, model, ids):
    rid = _submit(engine, ids)
    engine.run_to_completion()
    assert engine.requests[rid].output_ids == _hf_greedy(model, ids)


def test_batched_matches_hf(engine, model):
    rids = [_submit(engine, ids) for ids in PROMPTS]
    engine.run_to_completion()
    for rid, ids in zip(rids, PROMPTS):
        assert engine.requests[rid].output_ids == _hf_greedy(model, ids)


def test_staggered_arrivals_match_hf(engine, model):
    """Requests join mid-flight (continuous batching) and finish at different
    steps; blocks freed by finished sequences get reused by later ones."""
    refs = {}
    rids = []
    for i, ids in enumerate(PROMPTS * 2):
        rid = _submit(engine, ids)
        rids.append(rid)
        refs[rid] = _hf_greedy(model, ids)
        for _ in range(3 + i):
            engine.step()
    engine.run_to_completion()
    for rid in rids:
        assert engine.requests[rid].output_ids == refs[rid]
    assert engine.runner.cache.num_free_blocks == 256  # every block returned to the pool
