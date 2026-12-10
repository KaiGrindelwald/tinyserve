from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class EngineConfig:
    """Engine-level knobs. Model architecture params are read from the HF config at load time."""

    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"

    # KV cache geometry. Total cache slots = num_blocks * block_size (per layer).
    block_size: int = 16
    num_blocks: int = 512

    # Scheduler limits.
    max_batch_size: int = 32           # max sequences decoding together
    max_prefill_tokens: int = 2048     # token budget for prefills admitted per step
    max_model_len: int = 4096          # hard cap on prompt + generation length

    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    dtype: torch.dtype = field(default=None)  # resolved in __post_init__

    def __post_init__(self) -> None:
        if self.dtype is None:
            self.dtype = torch.float16 if self.device == "cuda" else torch.float32

    @property
    def total_slots(self) -> int:
        return self.num_blocks * self.block_size
