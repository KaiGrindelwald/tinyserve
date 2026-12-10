# tinyserve

[![ci](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

A small LLM inference engine built from scratch to understand how systems like
vLLM actually work: **paged KV-cache**, **continuous (iteration-level) batching**,
and a **streaming HTTP API** — no `model.generate`, no HF `past_key_values`.

Runs Qwen2-family models (default: `Qwen/Qwen2.5-0.5B-Instruct`; tested up to 1.5B).

## Why this exists

Calling `model.generate` per request serializes everything: one long request
blocks the queue, and short requests pay for it. Production engines fix this with
two ideas, both implemented here:

1. **Paged KV-cache** (`kv_cache.py`) — KV memory is a pool of fixed-size blocks.
   A sequence owns a *block table*, not a contiguous max-length buffer, so memory
   is allocated as generation proceeds and freed exactly on completion. No
   fragmentation, no worst-case preallocation.
2. **Continuous batching** (`scheduler.py`, `engine.py`) — scheduling happens per
   *iteration*, not per request. New requests join the decode batch at the next
   step; finished ones leave immediately and their blocks are recycled.

## Honest scope notes (read before quoting benchmarks)

- Attention over paged KV is done by **gathering** a sequence's blocks into a
  contiguous tensor before `scaled_dot_product_attention`. vLLM fuses this
  indirection into a custom kernel; the memory-management story is the same,
  the kernel story is not. This is the #1 known perf gap.
- Admission is **conservative**: a request is admitted only if blocks for
  `prompt + max_tokens` are free, so running requests can never OOM and no
  preemption is needed. vLLM allocates optimistically and preempts; that's the
  natural v2.
- Prefills run per-sequence (no chunked prefill, no prefix caching).
- Compare against the naive sequential HF baseline (included) for the headline
  number, and report vLLM as the ceiling. Do not claim vLLM parity.

## Quickstart

```bash
pip install -e ".[dev]"          # CPU torch is fine for everything except benchmarks

pytest                            # 15 offline tests, no downloads (what CI runs)
pytest -m slow                    # token-exact check vs HF on real Qwen2.5-0.5B (~1GB download)

uvicorn tinyserve.server:app --port 8000
curl -N -X POST localhost:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "Explain KV caching in two sentences.", "max_tokens": 100}'
curl localhost:8000/stats         # running / waiting / free KV blocks
```

## Testing

The core invariant: greedy output through tinyserve must equal HF
`model.generate` token-for-token. Any error in RoPE positions, GQA head
mapping, block-table indexing or scheduling breaks it immediately.

| suite | what it checks | downloads |
|---|---|---|
| `test_kv_cache.py` | block allocator: allocation, free, reuse, slot indexing | none |
| `test_equivalence_tiny.py` | token-exact vs HF on a tiny random Qwen2, with 4-token blocks: single, batched, and staggered arrivals (requests joining mid-flight); every block returned to the pool | none |
| `test_server.py` | SSE stream carries every token; `max_tokens=1` terminates; impossible requests get 400 and don't block the queue; 6 concurrent streams; blocks freed after | none |
| `test_equivalence.py` (`-m slow`) | the same token-exact check on real Qwen2.5-0.5B-Instruct | ~1GB |

Random weights make the offline check stricter, not weaker: logits are
near-uniform, so a small numerical error flips the argmax within a few tokens.

## Server design

The scheduler and KV cache are owned by one background task. HTTP handlers
never touch them: they validate the request, register its output queue, then
push it onto an inbox; client disconnects push onto an abort queue. The engine
loop drains both between steps and runs `step()` in a worker thread so the
event loop keeps serving. This rules out the two classic races in this design:
a token produced before the handler registered its queue (lost token, or a
stream that never ends), and the scheduler being mutated mid-step.

Requests that can never be admitted (more KV blocks than the pool holds, or a
prompt over the prefill budget) are rejected with 400 at submission. Under FCFS
admission they would otherwise sit at the head of the queue forever.

## Benchmarks

`bench/load_gen.py` replays a Poisson arrival trace (default 64 requests at
4 req/s, 128 output tokens) against tinyserve, and `--baseline` runs the same
prompts through sequential HF `generate`. It reports output-token throughput,
TTFT p50/p99 and inter-token latency. Run both on the same GPU:

```bash
python bench/load_gen.py --n 64 --rate 4 --max-tokens 128 --model Qwen/Qwen2.5-1.5B-Instruct
python bench/load_gen.py --baseline --n 64 --max-tokens 128 --model Qwen/Qwen2.5-1.5B-Instruct
```

## Layout

```
src/tinyserve/
  config.py        engine knobs (block size, pool size, batch limits)
  kv_cache.py      block allocator + paged KV storage
  model_runner.py  manual Qwen2 forward: RoPE, GQA, cache read/write
  scheduler.py     FCFS admission, iteration-level batching
  engine.py        step() loop tying it together
  server.py        FastAPI + SSE streaming
tests/             allocator, offline + real-model HF equivalence, HTTP/SSE tests
bench/             Poisson load generator + naive HF baseline
```
