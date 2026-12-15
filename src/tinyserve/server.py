"""FastAPI front end with server-sent-event streaming.

    uvicorn tinyserve.server:app --host 0.0.0.0 --port 8000

Model/engine knobs via env vars: TINYSERVE_MODEL, TINYSERVE_NUM_BLOCKS.

Threading model: the engine (scheduler + KV cache) is owned by a single
background task, `engine_loop`. Request handlers never touch the scheduler
directly; they push new requests into `inbox` and cancellations into
`aborts`, and the loop applies both between steps. `engine.step()` itself
runs in a worker thread so the event loop keeps serving while the GPU works.
"""
from __future__ import annotations

import asyncio
import json
import os
from collections import deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from tinyserve.config import EngineConfig
from tinyserve.detok import IncrementalDecoder
from tinyserve.engine import Engine
from tinyserve.sampler import SamplingParams
from tinyserve.scheduler import Request, State

engine: Engine | None = None
queues: dict[int, asyncio.Queue] = {}
inbox: deque[Request] = deque()
aborts: deque[int] = deque()
_wakeup: asyncio.Event | None = None


def _drain_control_queues() -> None:
    assert engine is not None
    while inbox:
        engine.submit(inbox.popleft())  # already validated by the handler
    while aborts:
        rid = aborts.popleft()
        engine.abort(rid)
        engine.requests.pop(rid, None)  # forget it: a long-running server must not keep every request


async def engine_loop() -> None:
    assert engine is not None and _wakeup is not None
    while True:
        _drain_control_queues()
        if not engine.scheduler.has_work():
            _wakeup.clear()
            await _wakeup.wait()
            continue
        produced = await asyncio.to_thread(engine.step)
        for req_id, toks in produced.items():
            q = queues.get(req_id)
            if q is None:
                continue  # client already gone
            for tok in toks:
                q.put_nowait(tok)
            if engine.requests[req_id].state is State.FINISHED:
                q.put_nowait(None)  # sentinel: stream done


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = Field(256, ge=1)
    temperature: float = Field(0.0, ge=0.0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    chat: bool = True  # apply the model's chat template


def create_app(cfg: EngineConfig | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        global engine, _wakeup
        engine = Engine(cfg or EngineConfig(
            model_name=os.environ.get("TINYSERVE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"),
            num_blocks=int(os.environ.get("TINYSERVE_NUM_BLOCKS", "512")),
        ))
        _wakeup = asyncio.Event()
        task = asyncio.create_task(engine_loop())
        yield
        task.cancel()
        queues.clear(); inbox.clear(); aborts.clear()

    app = FastAPI(title="tinyserve", lifespan=lifespan)

    @app.post("/generate")
    async def generate(body: GenerateRequest) -> StreamingResponse:
        assert engine is not None and _wakeup is not None
        params = SamplingParams(temperature=body.temperature, top_p=body.top_p,
                                max_tokens=body.max_tokens)
        req = engine.make_request(body.prompt, params, apply_chat_template=body.chat)
        try:
            engine.scheduler.validate(req)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

        # Register the queue BEFORE the engine can see the request, so no
        # token (or the end-of-stream sentinel) can be produced unobserved.
        q: asyncio.Queue = asyncio.Queue()
        queues[req.req_id] = q
        inbox.append(req)
        _wakeup.set()

        async def stream():
            finished = False
            detok = IncrementalDecoder(engine.tokenizer)
            try:
                while True:
                    tok = await q.get()
                    if tok is None:
                        finished = True
                        reason = engine.requests[req.req_id].finish_reason
                        tail = detok.flush()
                        if tail:
                            yield f"data: {json.dumps({'token': tail})}\n\n"
                        yield f"data: {json.dumps({'done': True, 'finish_reason': reason})}\n\n"
                        return
                    # one event per generated token; text may be "" while a multi-byte
                    # character is still incomplete (see detok.py)
                    yield f"data: {json.dumps({'token': detok.push(tok)})}\n\n"
            finally:
                queues.pop(req.req_id, None)
                if finished:
                    engine.requests.pop(req.req_id, None)
                else:  # client disconnected mid-stream: free its KV blocks
                    aborts.append(req.req_id)
                    _wakeup.set()

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.get("/stats")
    async def stats() -> dict:
        assert engine is not None
        return {
            "running": len(engine.scheduler.running),
            "waiting": len(engine.scheduler.waiting) + len(inbox),
            "free_blocks": engine.runner.cache.num_free_blocks,
            "total_blocks": engine.cfg.num_blocks,
        }

    return app


app = create_app()
