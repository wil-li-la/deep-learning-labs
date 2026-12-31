"""Lab 4：模型形狀、從實驗紀錄重算的 mIoU，以及訓練程式裡的 Dice loss 和物件貼上。"""
import importlib.util
import json
import sys

import pytest
import torch
import torch.nn.functional as F
from loader import ROOT, load_names, load_package

LAB = ROOT / "04-segmentation"
load_package("04-segmentation", "lab04_model")
from lab04_model.network import build_model  # noqa: E402


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"lab04_{name}", LAB / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def study(monkeypatch):
    """study_models.py 用 `from model.network import ...`，測試期間把 lab 4 的 model 放到那個名字下。"""
    monkeypatch.setitem(sys.modules, "model", sys.modules["lab04_model"])
    monkeypatch.setitem(sys.modules, "model.network", sys.modules["lab04_model.network"])
    return load_script("study_models")


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def test_final_model_shape_and_parameter_count():
    model = build_model().eval()
    with torch.no_grad():
        assert model(torch.rand(1, 3, 360, 480)).shape == (1, 11, 360, 480)
    assert n_params(model) == 3_221_179


def test_baselines(study):
    torch.manual_seed(0)
    base, skip = study.build("ta").eval(), study.build("ta_skip").eval()
    assert n_params(base) == 3_984_755
    assert n_params(skip) - n_params(base) == 3_190
    # skip 的 1x1 conv 初始化成 0，所以剛開始等於「把 baseline 的粗輸出分段放大」，輸出形狀不變
    assert skip.score8.weight.abs().sum() == 0 and skip.score16.weight.abs().sum() == 0
    with torch.no_grad():
        x = torch.rand(1, 3, 96, 96)
        assert skip(x).shape == base(x).shape == (1, 11, 96, 96)


def test_trained_wrapper_equals_final_model(study):
    """訓練時的放大寫在外層，最終版寫在 forward 裡；同一組權重要得到一樣的輸出。"""
    torch.manual_seed(0)
    trained, final = study.build("deeplab_ksac_res", 1.5).eval(), build_model().eval()
    final.load_state_dict({k.removeprefix("net."): v for k, v in trained.state_dict().items()})
    x = torch.rand(1, 3, 72, 96)
    with torch.no_grad():
        assert torch.allclose(trained(x), final(x), atol=1e-6)


def test_headline_numbers_come_from_the_run_records():
    table = {row["name"]: row for row in load_script("summarize_runs").collect()}
    assert table["M1"]["mean"] == pytest.approx(0.5641, abs=5e-5)
    assert table["M1"]["std"] == pytest.approx(0.0023, abs=5e-5)
    assert table["A3"]["mean"] == pytest.approx(0.6964, abs=5e-5)
    assert table["A3"]["std"] == pytest.approx(0.0031, abs=5e-5)
    assert min(table["A3"]["seeds"]) > max(table["R4"]["seeds"])
    for path in (LAB / "runs").glob("*/history.json"):
        run = json.loads(path.read_text(encoding="utf-8"))
        chosen = run["history"][run["selected_epoch"]]
        assert chosen["val_miou"] == pytest.approx(run["selected_val_miou"])


TRAIN = load_names(LAB / "train.py", ["THING_IDS", "objpaste", "soft_dice_loss"],
                   {"torch": torch, "F": F, "IGNORE_INDEX": 11, "NUM_CLASSES": 11})


def test_soft_dice_loss():
    y = torch.randint(0, 11, (2, 16, 16), generator=torch.Generator().manual_seed(0))
    y[:, :4] = 11  # void 像素
    perfect = F.one_hot(y.clamp(max=10), 11).permute(0, 3, 1, 2).float() * 100
    loss = TRAIN["soft_dice_loss"]
    assert loss(perfect, y) < 1e-3
    assert loss(-perfect, y) > 0.9
    changed = perfect.clone()
    changed[:, :, :4] = torch.randn(2, 11, 4, 16)
    assert torch.allclose(loss(changed, y), loss(perfect, y))  # void 的預測不影響 loss


def test_object_paste_only_moves_object_pixels():
    torch.manual_seed(3)
    y = torch.randint(0, 12, (4, 20, 20))
    x = y.unsqueeze(1).float().repeat(1, 3, 1, 1) + torch.arange(4).view(4, 1, 1, 1) * 100
    nx, ny = TRAIN["objpaste"](x, y)
    moved = nx[:, 0] != x[:, 0]
    assert moved.any()
    assert torch.isin(ny[moved], torch.tensor(TRAIN["THING_IDS"])).all()
    assert torch.equal(ny.float(), nx[:, 0] % 100)  # 影像和 label 一起搬
