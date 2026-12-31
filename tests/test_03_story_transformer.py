"""Lab 3：最重要的是 causal mask。看得到未來的 token，驗證分數會漂亮但模型沒有用。"""
import json
import math

import pytest
import torch
from loader import ROOT, load_package

load_package("03-story-transformer", "lab03_model")
from lab03_model.transformer import build_model  # noqa: E402

FINAL = dict(vocab_size=8000, max_len=128, d_model=256, n_heads=8, n_layers=4, d_ff=1024, dropout=0.1, pad_id=0)
TINY = dict(vocab_size=50, max_len=32, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0, pad_id=0)
SEP = 4
RUNS = ROOT / "03-story-transformer" / "experiments"


def tiny(**kw):
    torch.manual_seed(0)
    return build_model({**TINY, **kw}).eval()


def tokens(batch=2, length=16):
    return torch.randint(5, 50, (batch, length), generator=torch.Generator().manual_seed(1))


def change_the_future(model, t):
    """把第 t 個之後的 token 全部換掉，回傳前 t 個位置的 logits 最大變化。"""
    a, b = tokens(), tokens()
    b[:, t:] = (b[:, t:] - 5 + 7) % 45 + 5
    with torch.no_grad():
        return (model(a)[:, :t] - model(b)[:, :t]).abs().max().item()


@pytest.mark.parametrize("t", [1, 5, 15])
def test_future_tokens_do_not_change_earlier_logits(t):
    assert change_the_future(tiny(), t) < 1e-6


def test_without_the_mask_the_future_leaks():
    """對照組：關掉 mask 之後同一個測試必須抓得到洩漏，否則上面的測試沒有意義。"""
    assert change_the_future(tiny(use_causal_mask=False), 5) > 1e-4


def test_padding_does_not_change_real_positions():
    model, ids = tiny(), tokens()
    padded = torch.cat([ids, torch.zeros(2, 6, dtype=torch.long)], dim=1)
    with torch.no_grad():
        assert torch.allclose(model(padded)[:, :16], model(ids), atol=1e-5)


def test_parameter_counts():
    def count(**kw):
        return sum(p.numel() for p in build_model({**FINAL, **kw}).parameters())
    assert count() == 7_296_320
    assert count(tie_weights=True) == 5_248_320
    assert count(tie_weights=True, ending_adapter=True, sep_id=SEP) == 5_281_920


def test_ending_adapter_starts_as_identity_and_only_touches_the_ending():
    base, model = tiny(tie_weights=True), tiny(tie_weights=True, ending_adapter=True, sep_id=SEP)
    model.load_state_dict(base.state_dict(), strict=False)
    ids = tokens(1)
    ids[0, [2, 5, 8, 11]] = SEP  # 第 4 個 SEP 在位置 11，之後才是結局
    with torch.no_grad():
        assert torch.allclose(model(ids), base(ids), atol=1e-6)
        torch.nn.init.normal_(model.ending_adapter.up.weight)
        diff = (model(ids) - base(ids)).abs().amax(-1)[0]
    assert diff[:11].max() < 1e-6 and diff[11:].min() > 1e-4


def test_too_long_input_is_rejected():
    with pytest.raises(ValueError):
        tiny()(torch.ones(1, 33, dtype=torch.long))


def test_recorded_runs_are_consistent():
    """每次實驗存的 PPL 都要等於 exp(loss)，而且選到的是驗證 loss 最低的 epoch。"""
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in RUNS.glob("**/run.json")]
    assert len(runs) == 18
    for run in runs:
        res, epoch = run["results"], run["model"]["selected_epoch"]
        assert res["val_ending_ppl"] == pytest.approx(math.exp(res["val_ending_loss"]), rel=1e-6)
        assert min(res["history"], key=lambda h: h["val_ending_loss"])["epoch"] == epoch, run["run_id"]
