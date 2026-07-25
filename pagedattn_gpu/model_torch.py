"""GPT-style decoder in PyTorch, mirroring ``pagedattn/model.py``.

Runs on CPU or CUDA. Three ways to get weights:

* random init (fixed seed) — for correctness self-checks;
* :meth:`from_numpy` — copy weights from the NumPy ``GPT`` so the torch backend
  can be cross-checked against the already-proven NumPy oracle; and
* :meth:`from_pretrained_gpt2` — load real GPT-2 weights via ``transformers``
  (needs network; use on Colab/Kaggle) so generation is *actually coherent*.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from pagedattn.config import ModelConfig
from .attention_torch import dense_attention, paged_attention, write_kv_to_cache
from .kv_cache_torch import TorchKVCachePool


@dataclass
class SeqForwardMeta:
    q_len: int
    context_len: int
    block_table: list[int]


def _layer_norm(x, g, b, eps):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return (x - mu) / torch.sqrt(var + eps) * g + b


def _gelu(x):
    return 0.5 * x * (1.0 + torch.tanh((2.0 / torch.pi) ** 0.5 * (x + 0.044715 * x ** 3)))


class TorchLayer(nn.Module):
    def __init__(self, h: int, kv_dim: int, inter: int) -> None:
        super().__init__()
        self.ln1_g = nn.Parameter(torch.ones(h)); self.ln1_b = nn.Parameter(torch.zeros(h))
        self.Wq = nn.Parameter(torch.empty(h, h)); self.bq = nn.Parameter(torch.zeros(h))
        self.Wk = nn.Parameter(torch.empty(h, kv_dim)); self.bk = nn.Parameter(torch.zeros(kv_dim))
        self.Wv = nn.Parameter(torch.empty(h, kv_dim)); self.bv = nn.Parameter(torch.zeros(kv_dim))
        self.Wo = nn.Parameter(torch.empty(h, h)); self.bo = nn.Parameter(torch.zeros(h))
        self.ln2_g = nn.Parameter(torch.ones(h)); self.ln2_b = nn.Parameter(torch.zeros(h))
        self.W1 = nn.Parameter(torch.empty(h, inter)); self.b1 = nn.Parameter(torch.zeros(inter))
        self.W2 = nn.Parameter(torch.empty(inter, h)); self.b2 = nn.Parameter(torch.zeros(h))


class GPTTorch(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        h = config.hidden_size
        kv_dim = config.num_kv_heads * config.head_dim
        self.wte = nn.Parameter(torch.empty(config.vocab_size, h))
        self.wpe = nn.Parameter(torch.empty(config.max_position_embeddings, h))
        self.layers = nn.ModuleList(
            [TorchLayer(h, kv_dim, config.intermediate_size) for _ in range(config.num_layers)]
        )
        self.lnf_g = nn.Parameter(torch.ones(h)); self.lnf_b = nn.Parameter(torch.zeros(h))
        self.eps = config.layer_norm_eps
        self.scale = 1.0 / (config.head_dim ** 0.5)
        self._init_random(config.seed)

    def _init_random(self, seed: int) -> None:
        g = torch.Generator().manual_seed(seed)
        s = 0.02
        with torch.no_grad():
            self.wte.normal_(0, s, generator=g); self.wpe.normal_(0, s, generator=g)
            for layer in self.layers:
                for name, p in layer.named_parameters():
                    if name.startswith("W"):
                        p.normal_(0, s, generator=g)

    @property
    def device(self):
        return self.wte.device

    def _split_heads(self, x, num_heads):
        return x.reshape(x.shape[0], num_heads, self.config.head_dim)

    def forward(self, kv_cache: TorchKVCachePool, input_ids: torch.Tensor, positions: torch.Tensor,
                slot_mapping: list[tuple[int, int]], seq_metas: list[SeqForwardMeta]) -> torch.Tensor:
        cfg = self.config
        hidden = self.wte[input_ids] + self.wpe[positions]
        segments, cursor = [], 0
        for meta in seq_metas:
            segments.append((cursor, cursor + meta.q_len)); cursor += meta.q_len

        for li, p in enumerate(self.layers):
            normed = _layer_norm(hidden, p.ln1_g, p.ln1_b, self.eps)
            q = self._split_heads(normed @ p.Wq + p.bq, cfg.num_heads)
            k = self._split_heads(normed @ p.Wk + p.bk, cfg.num_kv_heads)
            v = self._split_heads(normed @ p.Wv + p.bv, cfg.num_kv_heads)
            write_kv_to_cache(kv_cache.key[li], kv_cache.value[li], slot_mapping, k, v)

            attn_out = torch.empty(hidden.shape[0], cfg.num_heads, cfg.head_dim,
                                   device=hidden.device, dtype=hidden.dtype)
            for (lo, hi), meta in zip(segments, seq_metas):
                attn_out[lo:hi] = paged_attention(
                    q[lo:hi], kv_cache.key[li], kv_cache.value[li],
                    meta.block_table, meta.context_len, self.scale, cfg.num_queries_per_kv,
                )
            hidden = hidden + attn_out.reshape(hidden.shape[0], cfg.hidden_size) @ p.Wo + p.bo
            normed2 = _layer_norm(hidden, p.ln2_g, p.ln2_b, self.eps)
            hidden = hidden + _gelu(normed2 @ p.W1 + p.b1) @ p.W2 + p.b2

        hidden = _layer_norm(hidden, self.lnf_g, self.lnf_b, self.eps)
        last_idx = [hi - 1 for (_, hi) in segments]
        return hidden[last_idx] @ self.wte.t()

    def forward_dense(self, token_ids: list[int]) -> torch.Tensor:
        cfg = self.config
        T = len(token_ids)
        ids = torch.tensor(token_ids, device=self.device, dtype=torch.long)
        positions = torch.arange(T, device=self.device)
        hidden = self.wte[ids] + self.wpe[positions]
        for p in self.layers:
            normed = _layer_norm(hidden, p.ln1_g, p.ln1_b, self.eps)
            q = self._split_heads(normed @ p.Wq + p.bq, cfg.num_heads)
            k = self._split_heads(normed @ p.Wk + p.bk, cfg.num_kv_heads)
            v = self._split_heads(normed @ p.Wv + p.bv, cfg.num_kv_heads)
            attn = dense_attention(q, k, v, self.scale, cfg.num_queries_per_kv)
            hidden = hidden + attn.reshape(T, cfg.hidden_size) @ p.Wo + p.bo
            normed2 = _layer_norm(hidden, p.ln2_g, p.ln2_b, self.eps)
            hidden = hidden + _gelu(normed2 @ p.W1 + p.b1) @ p.W2 + p.b2
        hidden = _layer_norm(hidden, self.lnf_g, self.lnf_b, self.eps)
        return hidden @ self.wte.t()

    # -- weight ingestion -----------------------------------------------------
    @classmethod
    def from_numpy(cls, np_model, device: str = "cpu") -> "GPTTorch":
        """Copy weights from the NumPy ``GPT`` for cross-backend verification."""
        m = cls(np_model.config).to(device)
        t = lambda a: torch.from_numpy(a).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            m.wte.copy_(t(np_model.wte)); m.wpe.copy_(t(np_model.wpe))
            for tl, npl in zip(m.layers, np_model.layers):
                for key in ["ln1_g", "ln1_b", "Wq", "bq", "Wk", "bk", "Wv", "bv",
                            "Wo", "bo", "ln2_g", "ln2_b", "W1", "b1", "W2", "b2"]:
                    getattr(tl, key).copy_(t(npl[key]))
            m.lnf_g.copy_(t(np_model.lnf_g)); m.lnf_b.copy_(t(np_model.lnf_b))
        return m

    @classmethod
    def from_pretrained_gpt2(cls, name: str = "gpt2", device: str = "cpu") -> tuple["GPTTorch", object]:
        """Load real GPT-2 weights via ``transformers`` (needs network access).

        Returns ``(model, tokenizer)``. GPT-2's architecture matches this one:
        learned positional embeddings, tied output embedding, GELU-tanh, and
        multi-head attention (num_kv_heads == num_heads).
        """
        from transformers import GPT2LMHeadModel, GPT2TokenizerFast  # lazy import

        hf = GPT2LMHeadModel.from_pretrained(name)
        tok = GPT2TokenizerFast.from_pretrained(name)
        hf_cfg = hf.config
        cfg = ModelConfig(
            vocab_size=hf_cfg.vocab_size, hidden_size=hf_cfg.n_embd,
            num_layers=hf_cfg.n_layer, num_heads=hf_cfg.n_head,
            num_kv_heads=hf_cfg.n_head, intermediate_size=4 * hf_cfg.n_embd,
            max_position_embeddings=hf_cfg.n_positions, layer_norm_eps=hf_cfg.layer_norm_epsilon,
        )
        m = cls(cfg).to(device)
        sd = hf.state_dict()
        h = cfg.hidden_size

        def g(k):
            return sd[k].to(device=device, dtype=torch.float32)

        with torch.no_grad():
            m.wte.copy_(g("transformer.wte.weight"))
            m.wpe.copy_(g("transformer.wpe.weight"))
            for i, layer in enumerate(m.layers):
                pre = f"transformer.h.{i}."
                layer.ln1_g.copy_(g(pre + "ln_1.weight")); layer.ln1_b.copy_(g(pre + "ln_1.bias"))
                # GPT-2 Conv1D weight is stored as [in, out] -> use directly.
                c_attn_w = g(pre + "attn.c_attn.weight"); c_attn_b = g(pre + "attn.c_attn.bias")
                layer.Wq.copy_(c_attn_w[:, :h]); layer.bq.copy_(c_attn_b[:h])
                layer.Wk.copy_(c_attn_w[:, h:2 * h]); layer.bk.copy_(c_attn_b[h:2 * h])
                layer.Wv.copy_(c_attn_w[:, 2 * h:]); layer.bv.copy_(c_attn_b[2 * h:])
                layer.Wo.copy_(g(pre + "attn.c_proj.weight")); layer.bo.copy_(g(pre + "attn.c_proj.bias"))
                layer.ln2_g.copy_(g(pre + "ln_2.weight")); layer.ln2_b.copy_(g(pre + "ln_2.bias"))
                layer.W1.copy_(g(pre + "mlp.c_fc.weight")); layer.b1.copy_(g(pre + "mlp.c_fc.bias"))
                layer.W2.copy_(g(pre + "mlp.c_proj.weight")); layer.b2.copy_(g(pre + "mlp.c_proj.bias"))
            m.lnf_g.copy_(g("transformer.ln_f.weight")); m.lnf_b.copy_(g("transformer.ln_f.bias"))
        return m, tok
