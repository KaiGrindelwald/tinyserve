from __future__ import annotations

import torch


class PagedKVCache:
    """Block-paged KV storage, vLLM-style at the memory-management level.

    The physical cache is one preallocated tensor per K and V:
        [num_layers, num_blocks, block_size, num_kv_heads, head_dim]
    A sequence owns an ordered list of block ids (its "block table"). Logical
    token position p of a sequence lives at (block_table[p // block_size], p % block_size).

    Design note: production engines (vLLM) fuse the block-table indirection into
    the attention kernel. Here we `gather()` a sequence's KV into a contiguous
    tensor before attention — same memory-management story (no fragmentation,
    no per-sequence max-length preallocation), simpler kernel story. The README
    is explicit about this trade-off.
    """

    def __init__(self, num_layers: int, num_blocks: int, block_size: int,
                 num_kv_heads: int, head_dim: int, dtype: torch.dtype, device: str) -> None:
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        shape = (num_layers, num_blocks, block_size, num_kv_heads, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        # Flat views: [num_layers, num_blocks * block_size, kv_heads, head_dim].
        # Writing/reading via flat slot index = block_id * block_size + offset.
        self._k_flat = self.k.view(num_layers, num_blocks * block_size, num_kv_heads, head_dim)
        self._v_flat = self.v.view(num_layers, num_blocks * block_size, num_kv_heads, head_dim)

        self._free: list[int] = list(range(num_blocks))
        self._tables: dict[int, list[int]] = {}   # seq_id -> block ids
        self._table_t: dict[int, torch.Tensor] = {}  # same, as a tensor on the cache device
        self._lengths: dict[int, int] = {}        # seq_id -> tokens stored

    # ---- allocation ----------------------------------------------------

    @property
    def num_free_blocks(self) -> int:
        return len(self._free)

    @staticmethod
    def blocks_needed(num_tokens: int, block_size: int) -> int:
        return (num_tokens + block_size - 1) // block_size

    def allocate(self, seq_id: int, num_tokens: int) -> None:
        """Reserve enough blocks for `num_tokens` future tokens of a new sequence."""
        assert seq_id not in self._tables, f"seq {seq_id} already allocated"
        need = self.blocks_needed(num_tokens, self.block_size)
        if need > len(self._free):
            raise RuntimeError(f"KV cache OOM: need {need} blocks, have {len(self._free)}")
        self._tables[seq_id] = [self._free.pop() for _ in range(need)]
        self._table_t[seq_id] = torch.tensor(self._tables[seq_id], dtype=torch.long, device=self.k.device)
        self._lengths[seq_id] = 0

    def free(self, seq_id: int) -> None:
        self._free.extend(self._tables.pop(seq_id))
        self._table_t.pop(seq_id)
        self._lengths.pop(seq_id)

    def seq_len(self, seq_id: int) -> int:
        return self._lengths[seq_id]

    # ---- read/write ----------------------------------------------------

    def _slot_indices(self, seq_id: int, start: int, count: int) -> torch.Tensor:
        # Vectorised: this runs for every sequence on every decode step, so a Python
        # loop over positions would cost O(sequence length) interpreter work per step.
        bs = self.block_size
        p = torch.arange(start, start + count, device=self.k.device)
        return self._table_t[seq_id][p // bs] * bs + p % bs

    def append(self, seq_id: int, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        """Write new tokens' K/V. k_new/v_new: [num_layers, T, kv_heads, head_dim]."""
        t = k_new.shape[1]
        start = self._lengths[seq_id]
        cap = len(self._tables[seq_id]) * self.block_size
        assert start + t <= cap, "append past reserved capacity — scheduler bug"
        idx = self._slot_indices(seq_id, start, t)
        self._k_flat[:, idx] = k_new
        self._v_flat[:, idx] = v_new
        self._lengths[seq_id] = start + t

    def gather(self, seq_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return contiguous K/V for the whole sequence: [num_layers, L, kv_heads, head_dim]."""
        idx = self._slot_indices(seq_id, 0, self._lengths[seq_id])
        return self._k_flat[:, idx], self._v_flat[:, idx]
