# Polish pass (Dec 2026)

Verified here: 19 passed (4 new), 4 deselected (`slow`: real-model download), on CPU torch.

## Fixed
- **Streaming garbled non-ASCII text.** `server.py` decoded each token alone (`tokenizer.decode([tok])`).
  Qwen's byte-level BPE splits Hindi, Telugu and emoji characters across tokens, so the SSE stream carried U+FFFD
  fragments. New `detok.py`: an incremental decoder with vLLM's prefix-offset/read-offset window, so the cost per
  token stays O(window). One SSE event per token is kept; its text may be empty while a character is incomplete.
  Tests use a byte-level tokenizer to show the naive way breaks and the new way reconstructs the text exactly.
- **Unbounded memory in the server.** `engine.requests` was never pruned. Finished and aborted requests are now
  dropped once their stream ends. Regression test; it fails on the old code.
- **Per-token Python loop on the decode hot path.** `PagedKVCache._slot_indices` built slot ids in a Python loop
  for every sequence on every step (O(sequence length) of interpreter work per step). Now one vectorised tensor
  expression over a cached block-table tensor.
- **README overclaimed.** It said memory "is allocated as generation proceeds"; admission actually reserves
  `prompt + max_tokens` up front. Reworded to say what the code does and how vLLM differs.

## Likely interview questions
1. If you reserve the whole length up front, what does paging buy you? (no contiguous allocation, no external
   fragmentation, exact recycling; the honest answer is that the capacity win of paging needs lazy allocation +
   preemption, which is the v2)
2. Why gather KV into a contiguous tensor? Cost? (a copy per layer per step; vLLM's PagedAttention kernel reads
   blocks in place; that's the #1 perf gap in the README)
3. Why does TTFT p99 jump to 2.78 s? (FCFS admission + per-sequence prefill: a burst queues behind long prefills;
   chunked prefill is the fix)
4. How do you know the output is correct? (token-for-token equivalence with HF generate on a tiny random model, CI)
5. Thread model: why is the engine single-owner? (scheduler and cache mutated only by the loop; handlers talk
   through inbox/abort queues)
