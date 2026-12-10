from __future__ import annotations

import itertools
import time

from tinyserve.config import EngineConfig
from tinyserve.model_runner import ModelRunner
from tinyserve.sampler import SamplingParams, sample
from tinyserve.scheduler import Request, Scheduler, State


class Engine:
    """Synchronous core: add_request() + step(). The server wraps this in asyncio.

    One step = admit new requests (prefill each, emitting its first token),
    then run one batched decode over everything running. Iteration-level
    batching falls out of calling step() in a loop: new requests join the
    decode batch at the next step boundary, they never wait for a running
    request to finish.
    """

    def __init__(self, cfg: EngineConfig) -> None:
        self.cfg = cfg
        self.runner = ModelRunner(cfg)
        self.scheduler = Scheduler(
            self.runner.cache, cfg.max_batch_size, cfg.max_prefill_tokens, cfg.max_model_len
        )
        self._ids = itertools.count()
        self.requests: dict[int, Request] = {}

    @property
    def tokenizer(self):
        return self.runner.tokenizer

    def make_request(self, prompt: str, params: SamplingParams | None = None,
                     apply_chat_template: bool = False) -> Request:
        """Tokenize and build a Request without scheduling it (thread-safe)."""
        params = params or SamplingParams()
        if apply_chat_template:
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True,
            )
        ids = self.tokenizer.encode(prompt)
        return Request(req_id=next(self._ids), prompt_ids=ids, params=params)

    def submit(self, req: Request) -> int:
        """Hand a Request to the scheduler. Call only from the thread that runs step()."""
        self.scheduler.add(req)  # validates first; raises ValueError on impossible requests
        self.requests[req.req_id] = req
        return req.req_id

    def add_request(self, prompt: str, params: SamplingParams | None = None,
                    apply_chat_template: bool = False) -> int:
        return self.submit(self.make_request(prompt, params, apply_chat_template))

    def abort(self, req_id: int) -> None:
        req = self.requests.get(req_id)
        if req is not None:
            self.scheduler.abort(req)

    def _emit(self, req: Request, token_id: int) -> None:
        if req.first_token_time is None:
            req.first_token_time = time.monotonic()
        req.output_ids.append(token_id)
        if token_id in self.runner.eos_ids:
            self.scheduler.finish(req, "stop")
        elif len(req.output_ids) >= req.params.max_tokens:
            self.scheduler.finish(req, "length")

    def step(self) -> dict[int, list[int]]:
        """Run one engine iteration. Returns {req_id: [new token ids, in order]}.

        A request admitted this step gets two tokens: one from its prefill and
        one from the batched decode that follows, so values are lists.
        """
        produced: dict[int, list[int]] = {}

        for req in self.scheduler.schedule():
            logits = self.runner.prefill(req.req_id, req.prompt_ids)
            tok = sample(logits, req.params)
            produced.setdefault(req.req_id, []).append(tok)
            self._emit(req, tok)

        batch = [r for r in self.scheduler.running if r.state is State.RUNNING]
        if batch:
            logits = self.runner.decode([r.req_id for r in batch], [r.last_token for r in batch])
            for i, req in enumerate(batch):
                tok = sample(logits[i], req.params)
                produced.setdefault(req.req_id, []).append(tok)
                self._emit(req, tok)

        return produced

    def run_to_completion(self) -> None:
        """Drain all queued work (used by benchmarks/tests, not the server)."""
        while self.scheduler.has_work():
            self.step()

    def output_text(self, req_id: int) -> str:
        return self.tokenizer.decode(self.requests[req_id].output_ids, skip_special_tokens=True)
