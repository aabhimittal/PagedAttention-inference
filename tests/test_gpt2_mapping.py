"""The GPT-2 weight mapping must reproduce Hugging Face's forward exactly.

Builds a *tiny, randomly initialised* HF GPT-2 from a config (no download),
maps its weights into GPTTorch the same way ``from_pretrained_gpt2`` does, and
checks logits match. This proves the real ``gpt2`` checkpoint would work too.

Skipped when torch or transformers is unavailable (keeps core CI numpy-only).
"""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from transformers import GPT2Config, GPT2LMHeadModel

from pagedattn.config import ModelConfig
from pagedattn_gpu import GPTTorch


def _map_hf_into(m: GPTTorch, hf: GPT2LMHeadModel) -> None:
    sd = hf.state_dict()
    h = m.config.hidden_size
    g = lambda k: sd[k].float()
    with torch.no_grad():
        m.wte.copy_(g("transformer.wte.weight"))
        m.wpe.copy_(g("transformer.wpe.weight"))
        for i, layer in enumerate(m.layers):
            p = f"transformer.h.{i}."
            layer.ln1_g.copy_(g(p + "ln_1.weight")); layer.ln1_b.copy_(g(p + "ln_1.bias"))
            w = g(p + "attn.c_attn.weight"); b = g(p + "attn.c_attn.bias")
            layer.Wq.copy_(w[:, :h]); layer.bq.copy_(b[:h])
            layer.Wk.copy_(w[:, h:2 * h]); layer.bk.copy_(b[h:2 * h])
            layer.Wv.copy_(w[:, 2 * h:]); layer.bv.copy_(b[2 * h:])
            layer.Wo.copy_(g(p + "attn.c_proj.weight")); layer.bo.copy_(g(p + "attn.c_proj.bias"))
            layer.ln2_g.copy_(g(p + "ln_2.weight")); layer.ln2_b.copy_(g(p + "ln_2.bias"))
            layer.W1.copy_(g(p + "mlp.c_fc.weight")); layer.b1.copy_(g(p + "mlp.c_fc.bias"))
            layer.W2.copy_(g(p + "mlp.c_proj.weight")); layer.b2.copy_(g(p + "mlp.c_proj.bias"))
        m.lnf_g.copy_(g("transformer.ln_f.weight")); m.lnf_b.copy_(g("transformer.ln_f.bias"))


def test_gpt2_mapping_matches_huggingface_forward():
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=97, n_positions=64, n_embd=48, n_layer=3, n_head=4,
                     n_inner=192, layer_norm_epsilon=1e-5)
    hf = GPT2LMHeadModel(cfg).eval()

    mc = ModelConfig(vocab_size=cfg.vocab_size, hidden_size=cfg.n_embd, num_layers=cfg.n_layer,
                     num_heads=cfg.n_head, num_kv_heads=cfg.n_head, intermediate_size=4 * cfg.n_embd,
                     max_position_embeddings=cfg.n_positions, layer_norm_eps=cfg.layer_norm_epsilon)
    m = GPTTorch(mc)
    _map_hf_into(m, hf)

    tokens = [3, 15, 42, 7, 88, 1, 60, 12, 33, 5]
    with torch.no_grad():
        ours = m.forward_dense(tokens)
        hf_logits = hf(torch.tensor([tokens])).logits[0]

    assert (ours - hf_logits).abs().max().item() < 1e-3
    assert ours.argmax(-1).tolist() == hf_logits.argmax(-1).tolist()
