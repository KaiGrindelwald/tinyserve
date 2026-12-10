from __future__ import annotations

import enum
import time
from collections import deque
from dataclasses import dataclass, field

from tinyserve.kv_cache import PagedKVCache
from tinyserve.sampler import SamplingParams


class State(enum.Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Request:
    req_id: int
    prompt_ids: list[int]
    params: SamplingParams
    state: State = State.WAITING
    output_ids: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    arrival_time: float = field(default_factory=time.monotonic)
    first_token_time: float | None = None

    @property
    def last_token(self) -> int:
        return self.output_ids[-1] if self.output_ids else self.prompt_ids[-1]


class Scheduler:
    """FCFS admission with iteration-level (continuous) batching.

    Admission policy — deliberately conservative: a request is only admitted if
    blocks for its FULL possible length (prompt + max_tokens) are free right now.
    That wastes some capacity vs. vLLM's optimistic allocation, but it means a
    running request can never hit cache OOM, so no preemption/swapping machinery
    is needed. The trade-off is documented in the README; preemption is the
    natural v2 feature.
    """

    def __init__(self, cache: PagedKVCache, max_batch_size: int,
                 max_prefill_tokens: int, max_model_len: int) -> None:
        self.cache = cache
        self.max_batch_size = max_batch_size
        self.max_prefill_tokens = max_prefill_tokens
        self.max_model_len = max_model_len
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []

    def validate(self, req: Request) -> None:
        """Raise ValueError if `req` can never be admitted. Reads only static
        limits, so it is safe to call from any thread."""
        total = len(req.prompt_ids) + req.params.max_tokens
        if total > self.max_model_len:
            raise ValueError(f"request length {total} exceeds max_model_len {self.max_model_len}")
        # Admission is FCFS, so a request that can never be admitted would block
        # the head of the queue forever. Reject it here instead.
        if PagedKVCache.blocks_needed(total, self.cache.block_size) > self.cache.num_blocks:
            raise ValueError(f"request needs more KV blocks than the cache holds ({self.cache.num_blocks})")
        if len(req.prompt_ids) > self.max_prefill_tokens:
            raise ValueError(f"prompt length {len(req.prompt_ids)} exceeds max_prefill_tokens {self.max_prefill_tokens}")

    def add(self, req: Request) -> None:
        self.validate(req)
        self.waiting.append(req)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> list[Request]:
        """Admit waiting requests within budget; returns the newly admitted (to prefill)."""
        admitted: list[Request] = []
        budget = self.max_prefill_tokens
        while self.waiting and len(self.running) + len(admitted) < self.max_batch_size:
            req = self.waiting[0]
            need = PagedKVCache.blocks_needed(
                len(req.prompt_ids) + req.params.max_tokens, self.cache.block_size
            )
            if need > self.cache.num_free_blocks or len(req.prompt_ids) > budget:
                break  # FCFS: don't skip ahead of the head request
            self.waiting.popleft()
            budget -= len(req.prompt_ids)
            self.cache.allocate(req.req_id, len(req.prompt_ids) + req.params.max_tokens)
            req.state = State.RUNNING
            admitted.append(req)
        self.running.extend(admitted)
        return admitted

    def finish(self, req: Request, reason: str) -> None:
        req.state = State.FINISHED
        req.finish_reason = reason
        self.running.remove(req)
        self.cache.free(req.req_id)

    def abort(self, req: Request) -> None:
        """Cancel a request in any state (e.g. the client disconnected)."""
        if req.state is State.RUNNING:
            self.finish(req, "abort")
        elif req.state is State.WAITING:
            self.waiting.remove(req)
            req.state = State.FINISHED
            req.finish_reason = "abort"
