"""Benchmark: Poisson-arrival load against the tinyserve engine (in-process)
and against a naive sequential HF `generate` baseline on the same prompts.

    python bench/load_gen.py --n 64 --rate 4.0 --max-tokens 128
    python bench/load_gen.py --baseline --n 64 --max-tokens 128

Reports throughput (output tok/s), TTFT and inter-token latency at p50/p99.
Run both on the same machine and quote both numbers together — the honest
comparison for the README table. vLLM on the same prompts is the reference
ceiling; report it too if installed.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

PROMPT_POOL = [
    "Explain what a hash map is to a beginner.",
    "Write a short poem about mountains.",
    "Summarize the plot of Romeo and Juliet in three sentences.",
    "What are the trade-offs between TCP and UDP?",
    "Give me five ideas for a weekend project in Python.",
    "Describe how photosynthesis works.",
    "What is the difference between a process and a thread?",
    "Write a haiku about the monsoon.",
]


def pct(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    return s[min(int(len(s) * p), len(s) - 1)]


def run_tinyserve(args) -> dict:
    from tinyserve.config import EngineConfig
    from tinyserve.engine import Engine
    from tinyserve.sampler import SamplingParams

    cfg = EngineConfig(model_name=args.model, num_blocks=args.num_blocks)
    engine = Engine(cfg)

    random.seed(0)
    arrivals = []
    t = 0.0
    for i in range(args.n):
        t += random.expovariate(args.rate)
        arrivals.append((t, random.choice(PROMPT_POOL)))

    start = time.monotonic()
    pending = list(arrivals)
    submitted: list[int] = []
    itl_samples: list[float] = []
    last_emit: dict[int, float] = {}

    while pending or engine.scheduler.has_work():
        now = time.monotonic() - start
        while pending and pending[0][0] <= now:
            _, prompt = pending.pop(0)
            rid = engine.add_request(prompt, SamplingParams(max_tokens=args.max_tokens),
                                     apply_chat_template=True)
            submitted.append(rid)
        if engine.scheduler.has_work():
            produced = engine.step()
            tnow = time.monotonic()
            for rid in produced:
                if rid in last_emit:
                    itl_samples.append(tnow - last_emit[rid])
                last_emit[rid] = tnow
        else:
            time.sleep(0.002)

    wall = time.monotonic() - start
    total_out = sum(len(engine.requests[r].output_ids) for r in submitted)
    ttfts = [engine.requests[r].first_token_time - engine.requests[r].arrival_time
             for r in submitted if engine.requests[r].first_token_time]
    return {
        "system": "tinyserve",
        "wall_s": round(wall, 2),
        "requests": len(submitted),
        "output_tokens": total_out,
        "throughput_tok_s": round(total_out / wall, 2),
        "ttft_p50_s": round(pct(ttfts, 0.50), 3),
        "ttft_p99_s": round(pct(ttfts, 0.99), 3),
        "itl_p50_ms": round(pct(itl_samples, 0.50) * 1000, 1),
        "itl_p99_ms": round(pct(itl_samples, 0.99) * 1000, 1),
    }


def run_baseline(args) -> dict:
    """Naive baseline: sequential HF generate, one request at a time —
    what you get without an inference engine."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()

    random.seed(0)
    prompts = [random.choice(PROMPT_POOL) for _ in range(args.n)]
    start = time.monotonic()
    total_out = 0
    latencies = []
    for p in prompts:
        text = tok.apply_chat_template([{"role": "user", "content": p}],
                                       tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to(device)
        t0 = time.monotonic()
        with torch.inference_mode():
            out = model.generate(**ids, max_new_tokens=args.max_tokens, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        latencies.append(time.monotonic() - t0)
        total_out += out.shape[1] - ids["input_ids"].shape[1]
    wall = time.monotonic() - start
    return {
        "system": "hf_sequential_baseline",
        "wall_s": round(wall, 2),
        "requests": len(prompts),
        "output_tokens": total_out,
        "throughput_tok_s": round(total_out / wall, 2),
        "request_latency_p50_s": round(pct(latencies, 0.50), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n", type=int, default=32, help="number of requests")
    ap.add_argument("--rate", type=float, default=4.0, help="Poisson arrivals/sec")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--num-blocks", type=int, default=512)
    ap.add_argument("--baseline", action="store_true", help="run naive HF baseline instead")
    args = ap.parse_args()

    result = run_baseline(args) if args.baseline else run_tinyserve(args)
    print(json.dumps(result, indent=2))
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    fname = out / f"{result['system']}_{int(time.time())}.json"
    fname.write_text(json.dumps(result, indent=2))
    print(f"saved -> {fname}")


if __name__ == "__main__":
    main()
