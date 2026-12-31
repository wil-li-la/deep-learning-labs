# LR range test：lr 從很小開始，每一步放大一點，看 loss 在哪個 lr 降得最快
# 用法：python analysis/lr_range_test.py（在專案根目錄跑）-> 輸出 analysis/lr_range_test.png
# 設定跟 baseline 一樣：同一個模型、Adam、L1、batch 128、hflip
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import evaluation as E  # noqa: E402
from model.cnn import ColorizationCNN  # noqa: E402

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
LR_MIN, LR_MAX, STEPS, BATCH = 1e-6, 1.0, 300, 128

lab = np.load(ROOT / "dataset/train_lab.npy")
L_all, ab_all = (torch.from_numpy(a) for a in E.normalize_lab(lab))


def run(seed):
    torch.manual_seed(seed)
    model = ColorizationCNN().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR_MIN)
    crit = nn.L1Loss()
    # 每一步 lr 乘上同一個倍數，300 步剛好從 1e-6 走到 1（在 log 軸上是等距的）
    mult = (LR_MAX / LR_MIN) ** (1 / (STEPS - 1))
    perm = torch.randperm(len(L_all))

    lrs, losses = [], []
    avg, best = 0.0, float("inf")
    for step in range(STEPS):
        idx = perm[step * BATCH:(step + 1) * BATCH]
        L, ab = L_all[idx], ab_all[idx]
        flip = torch.rand(len(idx)) < 0.5            # 一半的圖左右翻轉，跟訓練一樣
        L[flip], ab[flip] = L[flip].flip(-1), ab[flip].flip(-1)
        L, ab = L.to(DEVICE), ab.to(DEVICE)          # 不用 non_blocking（mps 會出事）

        lr = LR_MIN * mult ** step
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad()
        loss = crit(model(L), ab)
        loss.backward()
        opt.step()

        # loss 每步都很吵，用指數移動平均讓曲線平滑一點（/ (1 - 0.98^n) 是修正一開始偏小的問題）
        avg = 0.98 * avg + 0.02 * loss.item()
        smooth = avg / (1 - 0.98 ** (step + 1))
        lrs.append(lr)
        losses.append(smooth)
        best = min(best, smooth)
        if smooth > 4 * best:                        # loss 爆掉了就不用再往上了
            break
    return np.array(lrs), np.array(losses)


fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
for seed in (0, 1, 2):
    lrs, losses = run(seed)
    # 「降最快」= loss 對 log(lr) 的斜率最負的地方
    slope = np.gradient(losses, np.log10(lrs))
    steep = lrs[np.argmin(slope)]
    lowest = lrs[np.argmin(losses)]
    print(f"seed {seed}: 降最快的 lr = {steep:.1e}   loss 最低的 lr = {lowest:.1e}"
          f"   爆掉的 lr = {lrs[-1]:.1e}")
    ax.plot(lrs, losses, label=f"seed {seed}")

ax.axvline(1e-3, ls="--", c="grey", label="current lr = 1e-3")
ax.set_xscale("log")
ax.set_ylim(top=0.2)
ax.set_xlabel("learning rate")
ax.set_ylabel("train L1 loss (smoothed)")
ax.set_title("LR range test (baseline U-Net, Adam, batch 128)")
ax.legend()
plt.tight_layout()
plt.savefig(ROOT / "analysis/lr_range_test.png")
print("saved analysis/lr_range_test.png")
