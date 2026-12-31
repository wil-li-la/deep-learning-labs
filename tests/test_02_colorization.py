"""Lab 2：U-Net 的形狀、參數量，以及實驗表能不能從 results.json 重新產生。"""
import json
import shutil
import subprocess
import sys

import pytest
import torch
from loader import ROOT, load_package

ColorizationCNN = load_package("02-colorization", "lab02_model").ColorizationCNN
RUNS = ROOT / "02-colorization" / "runs"


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def test_forward_shape_and_parameter_count():
    model = ColorizationCNN()
    assert model(torch.rand(2, 1, 32, 32)).shape == (2, 2, 32, 32)
    assert n_params(model) == 1_947_746
    assert n_params(ColorizationCNN(use_global=True)) - n_params(model) == 65_792


def test_ablation_table_is_reproducible(tmp_path):
    copy = tmp_path / "runs"
    shutil.copytree(RUNS, copy)
    (copy / "ablation.md").unlink()
    subprocess.run([sys.executable, str(copy / "make_table.py")], check=True, capture_output=True)
    ours = (RUNS / "ablation.md").read_text(encoding="utf-8")
    assert (copy / "ablation.md").read_text(encoding="utf-8").strip() == ours.strip()


def test_final_model_numbers():
    final = json.loads((RUNS / "final" / "results.json").read_text(encoding="utf-8"))
    assert final["test_psnr"] == pytest.approx(25.390, abs=5e-4)
    assert final["best_epoch"] == 37
