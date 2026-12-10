from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SamplingParams:
    temperature: float = 0.0   # 0.0 = greedy
    top_p: float = 1.0
    max_tokens: int = 256


def sample(logits: torch.Tensor, params: SamplingParams) -> int:
    """Sample one token id from [vocab] logits."""
    if params.temperature <= 0.0:
        return int(logits.argmax().item())
    probs = torch.softmax(logits.float() / params.temperature, dim=-1)
    if params.top_p < 1.0:
        sorted_probs, sorted_idx = probs.sort(descending=True)
        cumulative = sorted_probs.cumsum(dim=-1)
        # Keep the smallest prefix with mass >= top_p (always keep the top token).
        cutoff = int((cumulative < params.top_p).sum().item()) + 1
        keep = sorted_idx[:cutoff]
        mask = torch.zeros_like(probs)
        mask[keep] = probs[keep]
        probs = mask / mask.sum()
    return int(torch.multinomial(probs, 1).item())
