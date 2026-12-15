"""HTTP/SSE layer tests against the tiny random model (no downloads)."""
import json
import threading

import pytest
from fastapi.testclient import TestClient

from conftest import StubTokenizer, tiny_config
from tinyserve.server import create_app


def _events(resp):
    return [json.loads(line[6:]) for line in resp.iter_lines() if line.startswith("data: ")]


@pytest.fixture()
def client(patch_loaders):
    with TestClient(create_app(tiny_config(num_blocks=64))) as c:
        yield c


def test_stream_has_every_token(client, model):
    """Regression: the prefill token used to be overwritten by the decode
    token in the same step and never reached the stream."""
    prompt, n = "hello there", 12
    with client.stream("POST", "/generate", json={"prompt": prompt, "max_tokens": n}) as r:
        assert r.status_code == 200
        ev = _events(r)
    tokens, done = ev[:-1], ev[-1]
    assert done == {"done": True, "finish_reason": "length"}
    assert len(tokens) == n

    import torch
    ids = StubTokenizer().encode(prompt)
    ref = model.generate(torch.tensor([ids]), max_new_tokens=n, do_sample=False,
                         attention_mask=torch.ones(1, len(ids), dtype=torch.long))
    expected = StubTokenizer().decode(ref[0, len(ids):].tolist())
    assert "".join(t["token"] for t in tokens) == expected


def test_single_token_request_terminates(client):
    """Regression: with max_tokens=1 the request finishes during prefill; the
    end-of-stream sentinel must still arrive."""
    with client.stream("POST", "/generate", json={"prompt": "x", "max_tokens": 1}) as r:
        ev = _events(r)
    assert len(ev) == 2 and ev[-1]["done"]


def test_impossible_request_rejected_not_queued(client):
    # 64 blocks * 4 tokens = 256 slots, max_model_len 256: this can never fit.
    r = client.post("/generate", json={"prompt": "a" * 200, "max_tokens": 100})
    assert r.status_code == 400
    # ...and it must not block the queue for a normal request behind it.
    with client.stream("POST", "/generate", json={"prompt": "ok", "max_tokens": 3}) as r:
        assert _events(r)[-1]["done"]


def test_concurrent_streams_and_blocks_freed(client):
    results = {}

    def go(i):
        with client.stream("POST", "/generate",
                           json={"prompt": f"req {i} " * (i + 1), "max_tokens": 8 + i}) as r:
            results[i] = _events(r)

    threads = [threading.Thread(target=go, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert sorted(results) == list(range(6))
    for i, ev in results.items():
        assert len(ev) == 8 + i + 1 and ev[-1]["done"]
    stats = client.get("/stats").json()
    assert stats["free_blocks"] == stats["total_blocks"]
    assert stats["running"] == 0 and stats["waiting"] == 0


def test_validation_errors(client):
    assert client.post("/generate", json={"prompt": "x", "max_tokens": 0}).status_code == 422
    assert client.post("/generate", json={"prompt": "x", "top_p": 0}).status_code == 422


def test_finished_requests_are_forgotten(client):
    """Regression: engine.requests grew forever in a long-running server."""
    import tinyserve.server as srv
    for i in range(3):
        with client.stream("POST", "/generate", json={"prompt": f"p{i}", "max_tokens": 4}) as r:
            assert _events(r)[-1]["done"]
    assert srv.engine.requests == {}
