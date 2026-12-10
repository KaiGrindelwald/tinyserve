from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from tinyserve.config import EngineConfig
from tinyserve.kv_cache import PagedKVCache


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


class ModelRunner:
    """Runs Qwen2-family models with an external paged KV cache.

    We deliberately do NOT use `model.generate` or HF's `past_key_values`.
    HF's nn.Modules are reused as weight containers (q_proj, mlp, norms, ...)
    so there is no error-prone state_dict remapping, but the forward pass —
    RoPE, GQA attention, cache reads/writes — is orchestrated here.

    Two entry points:
      prefill(seq_id, token_ids) -> logits of last position   [runs one sequence]
      decode(seq_ids, last_tokens) -> logits per sequence     [runs a batch]
    """

    def __init__(self, cfg: EngineConfig) -> None:
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        self.hf = AutoModelForCausalLM.from_pretrained(
            cfg.model_name, torch_dtype=cfg.dtype
        ).to(cfg.device).eval()

        hc = self.hf.config
        self.n_layers = hc.num_hidden_layers
        self.n_heads = hc.num_attention_heads
        self.n_kv_heads = hc.num_key_value_heads
        self.head_dim = getattr(hc, "head_dim", hc.hidden_size // hc.num_attention_heads)
        self.n_rep = self.n_heads // self.n_kv_heads

        # NOTE: assumes full attention (Qwen2.5 <=7B ships with sliding window disabled).
        assert not getattr(hc, "use_sliding_window", False), "sliding window not supported"

        # Precomputed RoPE tables (NeoX-style rotate-half, matches HF Llama/Qwen2).
        # transformers>=5 moved rope_theta into config.rope_parameters.
        rope_params = getattr(hc, "rope_parameters", None) or {}
        rope_theta = rope_params.get("rope_theta") or getattr(hc, "rope_theta", None)
        if rope_params.get("rope_type", "default") != "default":
            raise NotImplementedError(f"rope scaling '{rope_params['rope_type']}' not supported")
        inv_freq = 1.0 / (
            rope_theta **(torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        t = torch.arange(cfg.max_model_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.rope_cos = emb.cos().to(cfg.dtype).to(cfg.device)   # [max_len, head_dim]
        self.rope_sin = emb.sin().to(cfg.dtype).to(cfg.device)

        self.cache = PagedKVCache(
            self.n_layers, cfg.num_blocks, cfg.block_size,
            self.n_kv_heads, self.head_dim, cfg.dtype, cfg.device,
        )

        eos = self.hf.generation_config.eos_token_id
        self.eos_ids: set[int] = set(eos) if isinstance(eos, (list, tuple)) else {eos}

    # ---- shared per-layer pieces ----------------------------------------

    def _qkv(self, layer, h: torch.Tensor, positions: torch.Tensor):
        """h: [T, hidden] for the new tokens -> q [H,T,D], k/v [KV,T,D] with RoPE applied."""
        attn = layer.self_attn
        t = h.shape[0]
        q = attn.q_proj(h).view(t, self.n_heads, self.head_dim).transpose(0, 1)
        k = attn.k_proj(h).view(t, self.n_kv_heads, self.head_dim).transpose(0, 1)
        v = attn.v_proj(h).view(t, self.n_kv_heads, self.head_dim).transpose(0, 1)
        cos = self.rope_cos[positions]  # [T, D]
        sin = self.rope_sin[positions]
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        return q, k, v

    @staticmethod
    def _mlp(layer, h: torch.Tensor) -> torch.Tensor:
        m = layer.mlp
        return m.down_proj(F.silu(m.gate_proj(h)) * m.up_proj(h))

    # ---- prefill ---------------------------------------------------------

    @torch.inference_mode()
    def prefill(self, seq_id: int, token_ids: list[int]) -> torch.Tensor:
        """Process a full prompt for one sequence; writes KV, returns last-position logits."""
        ids = torch.tensor(token_ids, dtype=torch.long, device=self.cfg.device)
        t = ids.shape[0]
        positions = torch.arange(t, device=self.cfg.device)
        h = self.hf.model.embed_tokens(ids)  # [T, hidden]

        k_all = torch.empty(self.n_layers, t, self.n_kv_heads, self.head_dim,
                            dtype=self.cfg.dtype, device=self.cfg.device)
        v_all = torch.empty_like(k_all)

        for i, layer in enumerate(self.hf.model.layers):
            resid = h
            hn = layer.input_layernorm(h)
            q, k, v = self._qkv(layer, hn, positions)
            k_all[i] = k.transpose(0, 1)
            v_all[i] = v.transpose(0, 1)
            kr = k.repeat_interleave(self.n_rep, dim=0)  # GQA -> full heads
            vr = v.repeat_interleave(self.n_rep, dim=0)
            # No prior context exists at prefill time, so plain causal attention.
            o = F.scaled_dot_product_attention(
                q.unsqueeze(0), kr.unsqueeze(0), vr.unsqueeze(0), is_causal=True
            ).squeeze(0)
            o = o.transpose(0, 1).reshape(t, -1)
            h = resid + layer.self_attn.o_proj(o)
            h = h + self._mlp(layer, layer.post_attention_layernorm(h))

        self.cache.append(seq_id, k_all, v_all)
        h_last = self.hf.model.norm(h[-1:])
        return self.hf.lm_head(h_last)[0]  # [vocab]

    # ---- decode ----------------------------------------------------------

    @torch.inference_mode()
    def decode(self, seq_ids: list[int], last_tokens: list[int]) -> torch.Tensor:
        """One decode step for a batch of sequences; returns logits [B, vocab].

        Each sequence's KV is gathered into a padded [B, Lmax] layout with a
        boolean mask. B is small (max_batch_size), Lmax is the longest context.
        """
        b = len(seq_ids)
        dev = self.cfg.device
        lens = [self.cache.seq_len(s) for s in seq_ids]         # tokens already cached
        lmax = max(lens) + 1                                     # + the token being decoded
        ids = torch.tensor(last_tokens, dtype=torch.long, device=dev)
        positions = torch.tensor(lens, dtype=torch.long, device=dev)  # new token's position
        h = self.hf.model.embed_tokens(ids)  # [B, hidden]

        # Gather every sequence's cached KV once (all layers), then pad.
        gathered = [self.cache.gather(s) for s in seq_ids]

        # Mask: [B, 1, 1, Lmax]; True = may attend. Padding sits at the tail.
        mask = torch.zeros(b, 1, 1, lmax, dtype=torch.bool, device=dev)
        for j, ln in enumerate(lens):
            mask[j, :, :, : ln + 1] = True

        k_new_all = torch.empty(self.n_layers, b, 1, self.n_kv_heads, self.head_dim,
                                dtype=self.cfg.dtype, device=dev)
        v_new_all = torch.empty_like(k_new_all)

        for i, layer in enumerate(self.hf.model.layers):
            resid = h
            hn = layer.input_layernorm(h)

            attn = layer.self_attn
            q = attn.q_proj(hn).view(b, self.n_heads, self.head_dim)
            k = attn.k_proj(hn).view(b, self.n_kv_heads, self.head_dim)
            v = attn.v_proj(hn).view(b, self.n_kv_heads, self.head_dim)
            cos = self.rope_cos[positions].unsqueeze(1)  # [B, 1, D] — broadcasts over heads
            sin = self.rope_sin[positions].unsqueeze(1)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            k_new_all[i] = k.unsqueeze(1)
            v_new_all[i] = v.unsqueeze(1)

            # Padded past KV: [B, Lmax, KV, D] (last valid slot holds the new token).
            k_pad = torch.zeros(b, lmax, self.n_kv_heads, self.head_dim, dtype=self.cfg.dtype, device=dev)
            v_pad = torch.zeros_like(k_pad)
            for j, (kg, vg) in enumerate(gathered):
                k_pad[j, : lens[j]] = kg[i]
                v_pad[j, : lens[j]] = vg[i]
            k_pad[torch.arange(b), positions] = k
            v_pad[torch.arange(b), positions] = v

            kr = k_pad.permute(0, 2, 1, 3).repeat_interleave(self.n_rep, dim=1)  # [B, H, Lmax, D]
            vr = v_pad.permute(0, 2, 1, 3).repeat_interleave(self.n_rep, dim=1)
            qb = q.unsqueeze(2)  # [B, H, 1, D]
            o = F.scaled_dot_product_attention(qb, kr, vr, attn_mask=mask).squeeze(2)
            h = resid + attn.o_proj(o.reshape(b, -1))
            h = h + self._mlp(layer, layer.post_attention_layernorm(h))

        for j, s in enumerate(seq_ids):
            self.cache.append(s, k_new_all[:, j], v_new_all[:, j])

        return self.hf.lm_head(self.hf.model.norm(h))  # [B, vocab]
