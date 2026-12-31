"""Lab 5：直接從 notebook 取出量化和剪枝的函式來測，不需要 GPU 和 Qwen3 權重。

notebook 裡的 `Entry` 和 `target_linears` 來自課程的 verify.py（不在 repo 裡），
這裡用只有必要欄位的替身。
"""
import re
from types import SimpleNamespace
from typing import Any, Literal, Optional

import pytest
import torch
from loader import ROOT, load_names


def target_linears(model):
    return {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}


NB = load_names(
    ROOT / "05-llm-compression" / "compression.ipynb",
    ["quantize_tensor", "dequantize_tensor", "find_clip_ratio", "quantize_model", "magnitude_mask", "_rowwise_mask",
     "collect_input_norms", "wanda_mask", "prune_model", "sparse_size_bits", "compress_model",
     "GS", "CLIP_GRID", "ALPHAS", "quant_groups", "dequant", "awq_search", "PLAN", "SHORT", "parse_plan",
     "group_scales", "rtn", "gptq"],
    {"torch": torch, "re": re, "Any": Any, "Literal": Literal, "Optional": Optional,
     "Entry": lambda **kw: SimpleNamespace(**{"elem_mask": None, **kw}), "target_linears": target_linears})
f = SimpleNamespace(**NB)


def weights(rows=16, cols=256, seed=0):
    return torch.randn(rows, cols, generator=torch.Generator().manual_seed(seed)) * 0.05


def mse(w, bits, g, **kw):
    q, s, z = f.quantize_tensor(w, bits, g, **kw)
    return (f.dequantize_tensor(q, s, z, g).float() - w).pow(2).mean().item()


@pytest.mark.parametrize("g", [-1, 0, 32, 128])
@pytest.mark.parametrize("symmetric", [True, False])
def test_rounding_error_is_at_most_half_a_step(g, symmetric):
    w = weights()
    q, s, z = f.quantize_tensor(w, 4, g, symmetric)
    lo, hi = (-8, 7) if symmetric else (0, 15)
    assert q.min() >= lo and q.max() <= hi
    err = (f.dequantize_tensor(q, s, z, g).float() - w).abs()
    step = s.float() if g == -1 else s.float().repeat_interleave(256 if g == 0 else g, dim=1)
    # 零點和 fp16 都要四捨五入，非對稱量化的邊界值最多差一格
    assert (err <= step * (0.51 if symmetric else 1.01)).all()


def test_more_bits_and_smaller_groups_reduce_the_error():
    w = weights()
    assert mse(w, 8, 128) < mse(w, 6, 128) < mse(w, 4, 128) < mse(w, 3, 128)
    assert mse(w, 4, 32) < mse(w, 4, 128) < mse(w, 4, 0) < mse(w, 4, -1)


def test_clip_search_beats_no_clipping_on_weight_error():
    w = weights()
    ratio = f.find_clip_ratio(w, 4, 128)
    assert ratio < 1.0
    assert mse(w, 4, 128, clip_ratio=ratio) < mse(w, 4, 128)


def test_masks_prune_the_exact_number_even_with_ties():
    w = torch.ones(8, 10)
    assert (~f.magnitude_mask(w, 0.35, "layer")).sum() == int(0.35 * 80)
    assert ((~f.magnitude_mask(w, 0.35, "row")).sum(1) == 3).all()


def test_wanda_keeps_small_weights_on_strong_inputs():
    w = torch.tensor([[1.0, 0.2, 0.9, 0.3]])
    norms = torch.tensor([0.1, 10.0, 0.1, 10.0])
    assert f.wanda_mask(w, norms, 0.5).tolist() == [[False, True, False, True]]
    assert f.magnitude_mask(w, 0.5).tolist() == [[True, False, True, False]]


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(20, 256)
        self.a = torch.nn.Linear(256, 256, bias=False)
        self.b = torch.nn.Linear(256, 128, bias=False)

    def forward(self, ids, use_cache=False):
        return self.b(torch.relu(self.a(self.emb(ids))))


def test_input_norms_match_a_direct_computation():
    torch.manual_seed(0)
    model, ids = Tiny(), torch.randint(0, 20, (3, 12))
    norms = f.collect_input_norms(model, ids, 3)
    assert torch.allclose(norms["a"], model.emb(ids).reshape(-1, 256).norm(dim=0), rtol=1e-4)
    assert not model.a._forward_pre_hooks and not model.b._forward_pre_hooks


@pytest.mark.parametrize("order", ["prune_then_quant", "quant_then_prune"])
def test_compress_model_does_not_touch_the_model(order):
    torch.manual_seed(0)
    model, ids = Tiny(), torch.randint(0, 20, (3, 12))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    recipe = dict(bits=4, group_size=128, clip=True, prune="wanda", sparsity=0.5)
    entries = f.compress_model(model, recipe, order, f.collect_input_norms(model, ids, 3))
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    for e in entries.values():
        assert e.elem_mask.float().mean() == 0.5
        assert e.q.numel() == e.elem_mask.sum()  # 只存留下來的權重


def test_storage_cost_formula():
    assert f.sparse_size_bits(1000, 0.5, 16) == 1000 + 500 * 16


def test_group_clip_never_increases_the_weighted_error():
    w, energy = weights(), torch.rand(256) + 0.1

    def error(clip):
        q, s = f.rtn(w, 4, energy, clip)
        return ((f.dequant(q, s).float() - w) ** 2 * energy).sum()

    assert error(True) < error(False)
    q, s = f.quant_groups(w, 4, energy)
    q2, s2 = f.rtn(w, 4, energy, True)
    assert torch.equal(q, q2) and torch.equal(s, s2)  # 最終配方和附錄實驗用的是同一個量化器


def correlated_inputs():
    g = torch.Generator().manual_seed(0)
    return torch.randn(2000, 32, generator=g) @ torch.randn(32, 256, generator=g) + 0.1 * torch.randn(2000, 256, generator=g)


def test_gptq_reduces_output_error_on_correlated_inputs():
    """GPTQ 的賣點：輸入彼此相關時，把前面的誤差補到後面的權重，輸出誤差會比直接四捨五入小。"""
    x, w = correlated_inputs(), weights()
    H = x.T @ x / len(x)
    out_err = {}
    for name, (q, s) in {"rtn": f.rtn(w, 3, torch.diag(H), False), "gptq": f.gptq(w, H, 3, False)}.items():
        out_err[name] = ((f.dequant(q, s).float() - w) @ x.T).pow(2).mean().item()
    assert out_err["gptq"] < 0.5 * out_err["rtn"]


def test_awq_scale_is_no_worse_than_plain_rounding():
    x, w = correlated_inputs() * torch.logspace(-1, 1, 256), weights()
    energy, xmean = x.pow(2).mean(0), x.abs().mean(0)
    col = f.awq_search(w, xmean, x, energy, 3)
    q, s = f.quant_groups(w * col.float(), 3, energy / col.float() ** 2)
    q0, s0 = f.quant_groups(w, 3, energy)

    def err(what):
        return ((what.float() - w) @ x.T).pow(2).sum()

    assert err(f.dequant(q, s, col)) <= err(f.dequant(q0, s0)) * 1.001


def test_plan_parser():
    plan = f.parse_plan("all4c,v3a")
    assert plan["self_attn.v_proj"] == (3, "a")
    assert plan["mlp.down_proj"] == (4, "c")
    assert len(plan) == 7
