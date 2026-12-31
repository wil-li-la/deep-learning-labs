# 診斷現在的模型到底卡在哪：只用訓練好的權重做分析，不訓練
# 用法：python analysis/diagnose.py runs/baseline   （在專案根目錄跑）
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import evaluation as E  # noqa: E402
from model.cnn import ColorizationCNN  # noqa: E402

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def predict(model, lab):
    """整個資料集丟進模型，回傳正規化的 ab (N, 2, 32, 32)。"""
    L, _ = E.normalize_lab(lab)
    out = np.empty((len(L), 2, 32, 32), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(L), 512):
            x = torch.from_numpy(L[i:i + 512]).to(DEVICE)   # 不用 non_blocking（mps 會出事）
            out[i:i + 512] = model(x).cpu().numpy()
    return out


def per_image_psnr(ab_norm, lab):
    """官方算法：每張圖各自算 PSNR。"""
    return E.psnr_from_ab(ab_norm, lab, per_image=True)


def pixel_sq_err(ab_norm, lab):
    """每個像素在 RGB 上的平方誤差（三個通道平均），shape (N, 32, 32)。"""
    pred = E.reconstruct_rgb(lab[..., 0], E.denormalize_ab(ab_norm)).astype(np.float64)
    gt = E.lab_to_rgb(lab).astype(np.float64)
    return ((pred - gt) ** 2).mean(axis=-1)


def main(run_dir):
    run_dir = Path(run_dir)
    model = ColorizationCNN()
    model.load_state_dict(torch.load(run_dir / "ckpt_cnn.pth", map_location="cpu")["state_dict"])
    model = model.to(DEVICE).eval()

    val = np.load(ROOT / "dataset/val_lab.npy")
    val_y = np.load(ROOT / "dataset/val_labels.npy")
    train = np.load(ROOT / "dataset/train_lab.npy")

    p_val = predict(model, val)
    ps_val = per_image_psnr(p_val, val)
    _, ab_true = E.normalize_lab(val)
    grey = np.zeros_like(p_val)
    ps_grey = per_image_psnr(grey, val)

    print(f"=== {run_dir.name} ===")

    # ---- 1. train vs val：同一個指標，才能說有沒有 overfit ----
    # 不做 augmentation，就是原圖
    ps_train = per_image_psnr(predict(model, train), train)
    print(f"\n[1] train PSNR {ps_train.mean():.3f}  vs  val PSNR {ps_val.mean():.3f}"
          f"   差 {ps_train.mean() - ps_val.mean():+.3f} dB")

    # ---- 2. 每個類別 ----
    print("\n[2] 每個類別（val）：模型 PSNR / 比全灰多幾 dB / 預測 chroma / 真實 chroma")
    gt_chroma_img = np.sqrt((val[..., 1:] ** 2).sum(-1)).mean(axis=(1, 2))
    pr_chroma_img = np.sqrt((E.denormalize_ab(p_val) ** 2).sum(-1)).mean(axis=(1, 2))
    for k, name in enumerate(CLASSES):
        m = val_y == k
        print(f"    {name:10s} {ps_val[m].mean():6.2f}   +{(ps_val[m] - ps_grey[m]).mean():.2f}"
              f"   {pr_chroma_img[m].mean():5.2f} / {gt_chroma_img[m].mean():5.2f}")

    # ---- 3. 什麼樣的圖難：照「真實顏色有多鮮豔」分組 ----
    print("\n[3] 照每張圖真實 chroma 分 4 組（val）：PSNR / 比全灰多幾 dB / 預測 chroma 是真實的幾 %")
    qs = np.quantile(gt_chroma_img, [0, .25, .5, .75, 1])
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = (gt_chroma_img >= lo) & (gt_chroma_img <= hi)
        print(f"    chroma {lo:5.1f}-{hi:5.1f}: {ps_val[m].mean():6.2f}   +{(ps_val[m] - ps_grey[m]).mean():.2f}"
              f"   {100 * pr_chroma_img[m].mean() / gt_chroma_img[m].mean():5.1f}%")

    # ---- 4. 比全灰還爛的圖 ----
    worse = ps_val < ps_grey
    print(f"\n[4] 比全灰還差的圖：{worse.mean() * 100:.1f}%"
          f"（這些圖平均輸 {(ps_grey[worse] - ps_val[worse]).mean():.2f} dB）")

    # ---- 5. 像素層級：誤差集中在哪 ----
    se = pixel_sq_err(p_val, val)                     # (N, 32, 32)
    Lch = val[..., 0]
    gy, gx = np.gradient(Lch, axis=(1, 2))
    edge = np.sqrt(gx ** 2 + gy ** 2)                 # L 的梯度大 = 邊緣
    print("\n[5] 像素層級（val）：各組佔總 RGB 平方誤差的比例")
    for label, x in [("亮度 L", Lch), ("邊緣強度", edge),
                     ("真實 chroma", np.sqrt((val[..., 1:] ** 2).sum(-1)))]:
        qs = np.quantile(x, [0, .25, .5, .75, 1])
        parts = []
        for lo, hi in zip(qs[:-1], qs[1:]):
            m = (x >= lo) & (x <= hi)
            parts.append(f"{100 * se[m].sum() / se.sum():4.1f}%")
        print(f"    {label:8s}（低 -> 高 四等分）: " + "  ".join(parts))

    # ---- 6. 理想答案（oracle）：如果某部分猜對，PSNR 能到多少 ----
    print("\n[6] oracle（val，官方 PSNR）")
    # (a) 只猜整張圖的「平均色調」，猜得完全正確（每張圖一個常數 ab）
    tint = np.broadcast_to(ab_true.mean(axis=(2, 3), keepdims=True), ab_true.shape)
    print(f"    (a) 每張圖只填正確的平均色調      : {per_image_psnr(tint, val).mean():.3f}")
    # (b) 模型的預測 + 把整張圖的色調偏移修正掉（局部細節還是模型的）
    fix = p_val - p_val.mean(axis=(2, 3), keepdims=True) + ab_true.mean(axis=(2, 3), keepdims=True)
    print(f"    (b) 模型預測 + 修正整張圖色調偏移  : {per_image_psnr(fix, val).mean():.3f}")
    # (c) 整個資料集把預測乘一個固定倍數（看是不是太淡 / 太濃）
    best = max(((s, per_image_psnr(p_val * s, val).mean()) for s in np.arange(0.6, 1.61, 0.1)),
               key=lambda t: t[1])
    print(f"    (c) 預測統一乘 s，最佳 s = {best[0]:.1f}       : {best[1]:.3f}"
          f"   （s = 1 是 {ps_val.mean():.3f}）")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/baseline")
