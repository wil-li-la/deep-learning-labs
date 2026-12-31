"""Compare groups of runs (3 seeds each) on val: mIoU, per-class IoU, rare-class recall/precision/pred÷GT,
object recall by size, boundary accuracy. Model type and input scale are read from each run's config.json.

Usage:
    python analysis/compare_runs.py NAME=run_prefix [NAME=run_prefix ...] [--json out.json] [--split train|val]
    e.g. python analysis/compare_runs.py R3=R2b DLv3p=T3_dlv3p
The first group is the reference for the Δ columns. Seeds 0,1,2 are expected as <prefix>_s0.._s2.
"""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import numpy as np, torch
from scipy import ndimage
from utils.dataset import CamVid, CLASSES, IGNORE_INDEX
from utils.metric import SegMetric
import study_models

args = [a for a in sys.argv[1:] if "=" in a]
out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
SPLIT = sys.argv[sys.argv.index("--split") + 1] if "--split" in sys.argv else "val"  # train：不做增強的訓練集（診斷用）
GROUPS = dict(a.split("=", 1) for a in args)
SEEDS = [0, 1, 2]
THINGS = {"Pole": 2, "SignSymbol": 6, "Car": 8, "Pedestrian": 9, "Bicyclist": 10}
SIZES = [(0, 300, "<300"), (300, 3000, "300-3k"), (3000, 10**9, ">3k")]
DB = [0, 3, 6, 11, 21, 10**9]; DL = ["0-2", "3-5", "6-10", "11-20", ">20"]
dev = "cuda" if torch.cuda.is_available() else "cpu"
val = CamVid("data", SPLIT); XY = [val[i] for i in range(len(val))]
gt_obj, gt_dist = [], []
for _, y in XY:
    y = y.numpy(); objs = []
    for c, cid in THINGS.items():
        lab, n = ndimage.label(y == cid)
        objs += [(c, cid, lab == j, (lab == j).sum()) for j in range(1, n + 1)]
    gt_obj.append(objs)
    e = np.zeros_like(y, bool); e[:, 1:] |= y[:, 1:] != y[:, :-1]; e[1:, :] |= y[1:, :] != y[:-1, :]
    gt_dist.append(ndimage.distance_transform_edt(~e))


def evaluate(run):
    d = ROOT / "runs" / run; cfg = json.load(open(d / "config.json"))
    model = study_models.build(cfg.get("model", "ta"), cfg.get("input_scale", 1.0)).to(dev).eval()
    model.load_state_dict(torch.load(d / "final_model.pth", map_location=dev))
    m = SegMetric(); rec = {c: [[] for _ in SIZES] for c in THINGS}; hit = np.zeros(len(DL)); tot = np.zeros(len(DL))
    with torch.no_grad():
        for k, (x, y) in enumerate(XY):
            p = model(x[None].to(dev)).argmax(1)[0].cpu().numpy(); yn = y.numpy(); m.update(p, yn)
            for c, cid, mk, a in gt_obj[k]:
                for b, (lo, hi, _) in enumerate(SIZES):
                    if lo <= a < hi: rec[c][b].append((p[mk] == cid).mean())
            v = yn != IGNORE_INDEX
            for b in range(len(DL)):
                mk = v & (gt_dist[k] >= DB[b]) & (gt_dist[k] < DB[b + 1]); hit[b] += (p[mk] == yn[mk]).sum(); tot[b] += mk.sum()
    cm = m.cm.astype(float); tp = np.diag(cm); h = json.load(open(d / "history.json"))
    return {"miou": m.miou(), "iou": m.iou().tolist(), "recall": (tp / cm.sum(1)).tolist(),
            "precision": (tp / np.maximum(cm.sum(0), 1)).tolist(), "pred_over_gt": (cm.sum(0) / cm.sum(1)).tolist(),
            "obj_recall": {c: [float(np.mean(v)) if v else None for v in rec[c]] for c in THINGS},
            "boundary_acc": (hit / tot).tolist(), "epoch": h["selected_epoch"], "n_params": h["n_params"],
            "train_minutes": h["train_minutes"]}


R = {g: [evaluate(f"{p}_s{s}") for s in SEEDS] for g, p in GROUPS.items()}
if out_json: json.dump(R, open(ROOT / out_json, "w"), indent=1)
G = list(GROUPS); ref = G[0]


def mean(g, key, i=None, j=None):
    v = [x[key] if i is None else (x[key][i] if j is None else x[key][i][j]) for x in R[g]]
    v = np.array([np.nan if t is None else t for t in v], dtype=float)
    return np.nanmean(v), (np.nanstd(v, ddof=1) if np.sum(~np.isnan(v)) > 1 else np.nan)


print(f"## {SPLIT} mIoU (3 seeds)\n\n| group | runs | params | mIoU | Δ vs " + ref + " | seeds | train min/run |\n|---|---|---|---|---|---|---|")
ref_miou = mean(ref, "miou")[0]
for g in G:
    mu, sd = mean(g, "miou")
    delta = "" if g == ref else f"{mu - ref_miou:+.4f}"
    seeds = " / ".join(f"{x['miou']:.4f}" for x in R[g])
    print(f"| {g} | {GROUPS[g]}_s* | {R[g][0]['n_params']/1e6:.2f}M | {mu:.4f} ± {sd:.4f} | {delta} | {seeds} | "
          f"{mean(g, 'train_minutes')[0]:.1f} |")
print("\n## per-class IoU (mean)\n\n| class | " + " | ".join(G) + " | " + " | ".join(f"{g}−{ref}" for g in G[1:]) + " |\n|---|" + "---|" * (2 * len(G) - 1))
for i, c in enumerate(CLASSES):
    v = {g: mean(g, "iou", i)[0] for g in G}
    print(f"| {c} | " + " | ".join(f"{v[g]:.3f}" for g in G) + " | " + " | ".join(f"{v[g]-v[ref]:+.3f}" for g in G[1:]) + " |")
print("\n## rare classes: recall / precision / pred÷GT\n\n| class | " + " | ".join(G) + " |\n|---|" + "---|" * len(G))
for c in ["Pole", "SignSymbol", "Fence", "Pedestrian", "Bicyclist"]:
    i = CLASSES.index(c)
    print(f"| {c} | " + " | ".join(f"{mean(g,'recall',i)[0]:.2f} / {mean(g,'precision',i)[0]:.2f} / ×{mean(g,'pred_over_gt',i)[0]:.2f}" for g in G) + " |")
print("\n## recall per GT object by area\n\n| class | " + " | ".join(f"{g} {s[2]}" for g in G for s in SIZES) + " |\n|---|" + "---|" * (3 * len(G)))
for c in THINGS:
    print(f"| {c} | " + " | ".join(f"{mean(g,'obj_recall',c,b)[0]:.2f}" for g in G for b in range(len(SIZES))) + " |")
print("\n## pixel accuracy by distance to GT boundary (px)\n\n| group | " + " | ".join(DL) + " |\n|---|" + "---|" * len(DL))
for g in G:
    print(f"| {g} | " + " | ".join(f"{mean(g,'boundary_acc',b)[0]:.3f}" for b in range(len(DL))) + " |")
