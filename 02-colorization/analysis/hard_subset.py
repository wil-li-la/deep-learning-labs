# 後段班分析：只看「全灰就很爛」的圖（灰階 vs 真實 PSNR < 20 dB），哪個實驗最能把它們拉上來
# 用法：python analysis/hard_subset.py（在專案根目錄跑）
#   -> 印表格 + analysis/hard_subset.png（挑幾張後段班的圖，看各實驗怎麼上色）
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import evaluation as E  # noqa: E402
from model.cnn import ColorizationCNN  # noqa: E402

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
THRESH = 20.0   # 全灰低於這個 dB 的就算後段班

# (資料夾, 名字, 建模型要的參數)；global_fc 要 use_global=True 才載得進去
RUNS = [
    ("baseline", "baseline", {}),
    ("global_fc", "+GAP+FC", {"use_global": True}),
    ("adamw_wd0.05", "AdamW", {}),
    ("l2_loss", "L2 loss", {}),
    ("logmse_loss", "log MSE", {}),
    ("l2_logmse", "L2+log", {}),
    ("ema", "EMA", {}),
    ("aug_bright", "EMA+bright", {}),
    ("aug_contrast", "EMA+contr", {}),
    ("aug_crop", "EMA+crop", {}),
    ("crop_50ep", "crop 50ep", {}),
    ("cosine", "cosine*", {}),          # * = 不是使用者要求的實驗，放著參考
]

val = np.load(ROOT / "dataset/val_lab.npy")
val_y = np.load(ROOT / "dataset/val_labels.npy")
L, _ = E.normalize_lab(val)

grey_ab = np.zeros((len(val), 2, 32, 32), dtype=np.float32)
ps_grey = E.psnr_from_ab(grey_ab, val, per_image=True)
hard = ps_grey < THRESH                  # 後段班
print(f"後段班（全灰 < {THRESH:.0f} dB）：{hard.sum()} / {len(val)} 張（{100 * hard.mean():.1f}%）"
      f"，全灰平均 {ps_grey[hard].mean():.2f} dB")
print("後段班各類別張數：" + "  ".join(f"{CLASSES[k]} {(val_y[hard] == k).sum()}" for k in range(10)))


def predict(name, kwargs):
    model = ColorizationCNN(**kwargs)
    model.load_state_dict(torch.load(ROOT / "runs" / name / "ckpt_cnn.pth", map_location="cpu")["state_dict"])
    model = model.to(DEVICE).eval()
    out = np.empty((len(L), 2, 32, 32), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(L), 512):
            out[i:i + 512] = model(torch.from_numpy(L[i:i + 512]).to(DEVICE)).cpu().numpy()  # 不用 non_blocking（mps 會出事）
    return out


def chroma(ab_norm):
    """每張圖的平均 chroma（顏色多鮮豔）。"""
    ab = E.denormalize_ab(ab_norm)
    return np.sqrt((ab ** 2).sum(-1)).mean(axis=(1, 2))


gt_chroma = np.sqrt((val[..., 1:] ** 2).sum(-1)).mean(axis=(1, 2))
print(f"後段班真實 chroma 平均 {gt_chroma[hard].mean():.2f}（其他圖 {gt_chroma[~hard].mean():.2f}）\n")

print(f"{'實驗':10s} {'後段班PSNR':>10s} {'比全灰+':>8s} {'有進步的%':>9s} {'預測chroma':>10s}"
      f" | {'其他圖PSNR':>10s} {'全部PSNR':>9s}")
preds = {}
for name, label, kwargs in RUNS:
    ab = predict(name, kwargs)
    ps = E.psnr_from_ab(ab, val, per_image=True)
    preds[label] = (ab, ps)
    gain = ps[hard] - ps_grey[hard]
    print(f"{label:10s} {ps[hard].mean():10.2f} {gain.mean():+8.2f} {100 * (gain > 0).mean():8.1f}%"
          f" {chroma(ab)[hard].mean():10.2f} | {ps[~hard].mean():10.2f} {ps.mean():9.3f}")

# 各類別：後段班裡每個實驗比全灰多幾 dB
print("\n後段班各類別：比全灰多幾 dB")
print(f"{'類別':10s} {'張數':>4s} " + " ".join(f"{lab:>9s}" for _, lab, _ in RUNS))
for k in range(10):
    m = hard & (val_y == k)
    if m.sum() == 0:
        continue
    print(f"{CLASSES[k]:10s} {m.sum():4d} " +
          " ".join(f"{(preds[lab][1][m] - ps_grey[m]).mean():+9.2f}" for _, lab, _ in RUNS))

# ---- 畫圖：從後段班隨機挑 10 張，看大家怎麼上色 ----
rng = np.random.default_rng(0)
pick = rng.choice(np.where(hard)[0], size=10, replace=False)
lab = val[pick]
cols = [("input (grey)", grey_ab[pick], ps_grey[pick]), ("ground truth", None, None)]
cols += [(label, preds[label][0][pick], preds[label][1][pick]) for _, label, _ in RUNS]
fig, axes = plt.subplots(len(pick), len(cols), figsize=(1.9 * len(cols), 2.0 * len(pick)), dpi=110)
for c, (title, ab, ps) in enumerate(cols):
    imgs = E.lab_to_rgb(lab) if ab is None else E.reconstruct_rgb(lab[..., 0], E.denormalize_ab(ab))
    for r in range(len(pick)):
        ax = axes[r, c]
        ax.imshow(imgs[r], interpolation="nearest")   # 32x32 很小，用 nearest 放大才不會糊
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0:
            ax.set_title(title, fontsize=10)
        if ps is not None:
            ax.set_xlabel(f"{ps[r]:.1f} dB", fontsize=9)
        if c == 0:
            ax.set_ylabel(CLASSES[val_y[pick[r]]], fontsize=10)
plt.tight_layout()
plt.savefig(ROOT / "analysis/hard_subset.png")
print("\nsaved analysis/hard_subset.png")
