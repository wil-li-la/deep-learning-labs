"""所有分割實驗共用的訓練程式。需要課程提供的 utils/（CamVid 讀取與 mIoU 計算）和 data/，兩者都不在 repo 裡。

TA = the course baseline (written by the teaching assistants). Defaults reproduce it; each flag switches one factor.
    --label-interp {bilinear,nearest}   how train_tf resizes the label map (TA: bilinear)
    --select {pixacc,miou}              which val score picks final_model.pth (TA: pixacc)
    --bn-diag                           also evaluate every epoch after re-estimating BN statistics
                                        on the (un-augmented) train set; diagnostic only, never used for selection
    --model {ta,ta_skip}                TA SmallFCN or + FCN-8s skips (study_models.py)
    --loss {ce,wce,ce_dice}             plain CE, class-weighted CE (median-frequency, clipped [0.2, 10]), or CE + soft Dice
    --scale-max                         upper bound of the train scale augmentation (TA 1.25)
    --lr, --epochs, --seed

Usage:  python train.py --run <name> [flags]
Writes runs/<name>/{config.json, history.json, final_model.pth, train.log}
"""
import argparse, copy, json, math, os, random, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from utils.dataset import CamVid, IGNORE_INDEX, NUM_CLASSES
from utils.metric import SegMetric
import study_models

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--label-interp", choices=["bilinear", "nearest"], default="bilinear")
ap.add_argument("--select", choices=["pixacc", "miou"], default="pixacc")
ap.add_argument("--bn-diag", action="store_true")
ap.add_argument("--model", choices=["ta", "ta_skip", "deeplab", "deeplab_ksac", "deeplab_ksac_db", "deeplab_ksac_r5914", "deeplab_ksac_res"], default="ta")
ap.add_argument("--label-smoothing", type=float, default=0.0, help="label smoothing in the CE term")
ap.add_argument("--objpaste", type=float, default=0.0, help="probability of object-only paste per batch (auto-research A2)")
ap.add_argument("--cutmix", type=float, default=0.0, help="probability of CutMix per batch")
ap.add_argument("--opt", choices=["adam", "adamw"], default="adam")
ap.add_argument("--wd", type=float, default=0.0, help="AdamW weight decay on conv/linear weights only")
ap.add_argument("--input-scale", type=float, default=1.0, help="upsample the input inside forward (experiment R4)")
ap.add_argument("--loss", choices=["ce", "wce", "ce_dice"], default="ce")
ap.add_argument("--scale-min", type=float, default=0.75, help="lower bound of the random scale in train_tf (TA: 0.75)")
ap.add_argument("--scale-max", type=float, default=1.25, help="upper bound of the random scale in train_tf (TA: 1.25)")
ap.add_argument("--scale-mode", choices=["uniform", "log"], default="uniform",
                help="sample s uniformly (TA) or uniformly in log space (centred on 1 when min·max = 1)")
args = ap.parse_args()

OUT = ROOT / "runs" / args.run
OUT.mkdir(parents=True, exist_ok=True)
json.dump(vars(args), open(OUT / "config.json", "w"), indent=1)
log_f = open(OUT / "train.log", "w")


def log(s):
    print(s, flush=True); log_f.write(s + "\n"); log_f.flush()


random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = 8
LAB_RESAMPLE = Image.BILINEAR if args.label_interp == "bilinear" else Image.NEAREST


def train_tf(img, lab):
    if random.random() < 0.5:
        img, lab = img.transpose(Image.FLIP_LEFT_RIGHT), lab.transpose(Image.FLIP_LEFT_RIGHT)
    W, H = img.size
    if args.scale_mode == "log":  # 實驗 R2：對數均勻，縮小與放大同倍數的機率相同
        s = math.exp(random.uniform(math.log(args.scale_min), math.log(args.scale_max)))
    else:                         # TA: uniform(0.75, 1.25)；實驗 R1: uniform(0.75, 2.0)
        s = random.uniform(args.scale_min, args.scale_max)
    size = (int(W * s), int(H * s))
    # label 是類別編號，不能做內插；TA 版本用 BILINEAR（--label-interp 切換）
    img, lab = img.resize(size, Image.BILINEAR), lab.resize(size, LAB_RESAMPLE)
    if s >= 1:
        x0, y0 = random.randint(0, size[0] - W), random.randint(0, size[1] - H)
        img, lab = img.crop((x0, y0, x0 + W, y0 + H)), lab.crop((x0, y0, x0 + W, y0 + H))
    else:
        pi, pl = Image.new("RGB", (W, H)), Image.new("L", (W, H), IGNORE_INDEX)
        x0, y0 = random.randint(0, W - size[0]), random.randint(0, H - size[1])
        pi.paste(img, (x0, y0)); pl.paste(lab, (x0, y0)); img, lab = pi, pl
    return img, lab


train_ds = CamVid("data", "train", transform=train_tf)
val_ds = CamVid("data", "val")
train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
val_dl = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=2, pin_memory=True)
if args.bn_diag:  # 不做增強的 train set，只用來重估 BN 統計量
    bn_dl = DataLoader(CamVid("data", "train"), batch_size=BATCH, shuffle=False, num_workers=2)

model = study_models.build(args.model, args.input_scale).to(dev)
n_params = sum(p.numel() for p in model.parameters())
log(f"config {vars(args)}  params {n_params:,}")


def cutmix(x, y):
    """CutMix：把 batch 內另一張圖的一個矩形區域連同 label 貼過來。"""
    lam = random.random()
    H, W = x.shape[-2:]
    h, w = int(H * math.sqrt(1 - lam)), int(W * math.sqrt(1 - lam))
    if h == 0 or w == 0:
        return x, y
    y0, x0 = random.randint(0, H - h), random.randint(0, W - w)
    perm = torch.randperm(x.size(0), device=x.device)
    x, y = x.clone(), y.clone()
    x[:, :, y0:y0 + h, x0:x0 + w] = x[perm, :, y0:y0 + h, x0:x0 + w]
    y[:, y0:y0 + h, x0:x0 + w] = y[perm, y0:y0 + h, x0:x0 + w]
    return x, y


THING_IDS = (2, 6, 8, 9, 10)  # Pole, SignSymbol, Car, Pedestrian, Bicyclist


def objpaste(x, y):
    """只貼物件：把 batch 內另一張圖中屬於物件類別的像素（影像 + label）貼到目標圖上，背景不動。"""
    perm = torch.randperm(x.size(0), device=x.device)
    ys = y[perm]
    m = torch.zeros_like(ys, dtype=torch.bool)
    for c in THING_IDS:
        m |= ys == c
    x, y = x.clone(), y.clone()
    x = torch.where(m.unsqueeze(1), x[perm], x)
    y = torch.where(m, ys, y)
    return x, y


def train_one_epoch(model, loader, opt, scaler, criterion):
    model.train(); tot, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        if args.cutmix > 0 and random.random() < args.cutmix:
            x, y = cutmix(x, y)
        if args.objpaste > 0 and random.random() < args.objpaste:
            x, y = objpaste(x, y)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(dev == "cuda")):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        tot += loss.item() * x.size(0); n += x.size(0)
    return tot / n


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval(); metric = SegMetric(); tot, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(dev == "cuda")):
            logits = model(x)
        tot += criterion(logits.float(), y).item() * x.size(0); n += x.size(0)
        metric.update(logits.argmax(1), y)
    return tot / n, metric


@torch.no_grad()
def recalibrated_copy(model):
    """複製模型，用目前的權重在整個 train set 上重算 BN 的 mean/var（累積平均，非 EMA）。"""
    m = copy.deepcopy(model)
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.reset_running_stats(); mod.momentum = None
    m.train()
    for x, _ in bn_dl:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(dev == "cuda")):
            m(x.to(dev))
    return m


# class weight（Model Study）：w_c = median(f) / f_c，裁切到 [0.2, 10]；f_c = train label 中類別 c 的像素比例
freq = np.zeros(NUM_CLASSES)
for name in train_ds.files:
    lab = np.asarray(train_ds.cache[name][1]).ravel()
    freq += np.bincount(lab[lab < NUM_CLASSES], minlength=NUM_CLASSES)
freq /= freq.sum()
class_w = np.clip(np.median(freq) / freq, 0.2, 10.0)
log("class weights " + " ".join(f"{w:.2f}" for w in class_w))
weight = torch.tensor(class_w, dtype=torch.float32, device=dev) if args.loss == "wce" else None
ce_loss = nn.CrossEntropyLoss(weight=weight, ignore_index=IGNORE_INDEX, label_smoothing=args.label_smoothing)


def soft_dice_loss(logits, y):
    """1 − 平均 soft Dice：每類 2·Σ(p·g) / (Σp + Σg)，void 像素排除，只平均 batch 中出現過的類別。"""
    valid = (y != IGNORE_INDEX).unsqueeze(1).float()
    p = logits.float().softmax(1) * valid
    g = F.one_hot(y.clamp(max=NUM_CLASSES - 1), NUM_CLASSES).permute(0, 3, 1, 2).float() * valid
    inter = (p * g).sum((0, 2, 3)); denom = p.sum((0, 2, 3)) + g.sum((0, 2, 3))
    dice = (2 * inter + 1.0) / (denom + 1.0)
    present = g.sum((0, 2, 3)) > 0
    return 1 - dice[present].mean()


def criterion(logits, y):
    loss = ce_loss(logits, y)
    if args.loss == "ce_dice":  # 實驗 R3：CE + 1.0 × soft Dice
        loss = loss + soft_dice_loss(logits, y)
    return loss


if args.opt == "adamw":  # decoupled weight decay，只套在 conv/linear 權重（ndim > 1），不套 BN 與 bias
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
else:
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))

hist, best, t_start = [], -1.0, time.time()
for ep in range(args.epochs):
    t0 = time.time()
    lr_now = opt.param_groups[0]["lr"]
    if hasattr(model, "set_dropblock_progress"):  # DropBlock 機率隨訓練進度線性上升
        model.set_dropblock_progress(ep / max(args.epochs - 1, 1))
    tr_loss = train_one_epoch(model, train_dl, opt, scaler, criterion)
    va_loss, m = evaluate(model, val_dl, criterion)
    sched.step()
    h = {"epoch": ep, "lr": lr_now, "train_loss": tr_loss, "val_loss": va_loss, "val_pixacc": m.pixel_acc(),
         "val_miou": m.miou(), "val_iou": [None if np.isnan(v) else float(v) for v in m.iou()]}
    if args.bn_diag:  # 保存/還原 RNG，讓診斷不影響訓練本身的隨機序列
        rng = (torch.get_rng_state(), random.getstate(), np.random.get_state())
        bl, bm = evaluate(recalibrated_copy(model), val_dl, criterion)
        torch.set_rng_state(rng[0]); random.setstate(rng[1]); np.random.set_state(rng[2])
        h.update(bnfix_val_loss=bl, bnfix_val_miou=bm.miou(), bnfix_val_pixacc=bm.pixel_acc())
    hist.append(h)
    score = h["val_pixacc"] if args.select == "pixacc" else h["val_miou"]
    if score > best:
        best = score; torch.save(model.state_dict(), OUT / "final_model.pth")
    extra = f"  [BN re-est: val {h['bnfix_val_loss']:.3f} mIoU {h['bnfix_val_miou']:.4f}]" if args.bn_diag else ""
    log(f"ep {ep:3d}  lr {lr_now:.2e}  train {tr_loss:.3f}  val {va_loss:.3f}  pixacc {h['val_pixacc']:.4f}"
        f"  mIoU {h['val_miou']:.4f}  best[{args.select}] {best:.4f}  {time.time()-t0:.0f}s{extra}")

sel = max(hist, key=lambda h: h["val_pixacc"] if args.select == "pixacc" else h["val_miou"])
json.dump({"n_params": n_params, "train_minutes": (time.time() - t_start) / 60, "selected_epoch": sel["epoch"],
           "selected_val_miou": sel["val_miou"], "selected_val_iou": sel["val_iou"], "history": hist},
          open(OUT / "history.json", "w"), indent=1)
log(f"selected epoch {sel['epoch']} by {args.select}: val mIoU {sel['val_miou']:.4f}  pixacc {sel['val_pixacc']:.4f}")
