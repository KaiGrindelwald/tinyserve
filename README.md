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
   A sequence owns a *block table*, not a contiguous buffer, so its blocks can be
   anywhere in the pool and are returned exactly on completion: no external
   fragmentation and no per-request contiguous allocation. Admission reserves
   blocks for `prompt + max_tokens` up front (see the scope notes below); vLLM
   instead allocates block by block and preempts when the pool runs out.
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

Tesla T4 (Google Colab), Qwen2.5-1.5B-Instruct in fp16, 64 requests with
Poisson arrivals at 4 req/s, up to 128 output tokens each.

| system | output tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | wall time |
|---|---|---|---|---|---|---|
| HF `generate`, one request at a time | 30.7 | n/a | n/a | n/a | n/a | 216.9 s |
| tinyserve | 276.2 | 38 ms | 2.78 s | 65.9 ms | 195.5 ms | 25.6 s |

Continuous batching gives 9.0x the output throughput of sequential `generate`
on the same GPU and model. This is a lower bound on tinyserve's capacity: the
last request only arrives after about 16 s, so the run is partly bounded by the
arrival rate. The baseline ignores arrival times and runs requests back to back
(p50 request latency 3.94 s), so only throughput is directly comparable. vLLM
would be the ceiling; it is not benchmarked here.

Reproduce (GPU):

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
