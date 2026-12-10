import pytest
import torch

from tinyserve.kv_cache import PagedKVCache


def make_cache(num_blocks=8, block_size=4, layers=2, kv_heads=2, head_dim=8):
    return PagedKVCache(layers, num_blocks, block_size, kv_heads, head_dim,
                        torch.float32, "cpu")


def test_allocate_and_free_roundtrip():
    c = make_cache()
    assert c.num_free_blocks == 8
    c.allocate(0, num_tokens=10)  # needs ceil(10/4) = 3 blocks
    assert c.num_free_blocks == 5
    c.free(0)
    assert c.num_free_blocks == 8


def test_oom_raises():
    c = make_cache(num_blocks=2, block_size=4)
    with pytest.raises(RuntimeError):
        c.allocate(0, num_tokens=100)


def test_append_gather_identity_across_block_boundary():
    c = make_cache(block_size=4)
    c.allocate(7, num_tokens=10)
    # Write 6 tokens (crosses the first block boundary), then 3 more.
    k1 = torch.randn(2, 6, 2, 8)
    v1 = torch.randn(2, 6, 2, 8)
    c.append(7, k1, v1)
    k2 = torch.randn(2, 3, 2, 8)
    v2 = torch.randn(2, 3, 2, 8)
    c.append(7, k2, v2)

    kg, vg = c.gather(7)
    assert kg.shape == (2, 9, 2, 8)
    assert torch.equal(kg, torch.cat([k1, k2], dim=1))
    assert torch.equal(vg, torch.cat([v1, v2], dim=1))


def test_interleaved_sequences_do_not_clobber():
    c = make_cache()
    c.allocate(1, num_tokens=6)
    c.allocate(2, num_tokens=6)
    ka = torch.full((2, 5, 2, 8), 1.0)
    kb = torch.full((2, 5, 2, 8), 2.0)
    c.append(1, ka, ka.clone())
    c.append(2, kb, kb.clone())
    kg1, _ = c.gather(1)
    kg2, _ = c.gather(2)
    assert torch.equal(kg1, ka)
    assert torch.equal(kg2, kb)


def test_append_past_capacity_asserts():
    c = make_cache()
    c.allocate(0, num_tokens=4)  # exactly 1 block
    k = torch.randn(2, 5, 2, 8)
    with pytest.raises(AssertionError):
        c.append(0, k, k.clone())
