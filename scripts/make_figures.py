"""從 repo 裡存的數字重畫各 lab README 的圖表，不需要資料集和 GPU。

用法（在 repo 最上層）：python scripts/make_figures.py
"""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "04-segmentation"))
from summarize_runs import collect  # noqa: E402

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": "#c2c2c2", "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 160})


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def save(fig, path):
    out = ROOT / path
    out.parent.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("wrote", path)


def lab1():
    res = read("01-cnn-from-scratch/results.json")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for key, name, color in (("pytorch_adam", "PyTorch, Adam", ORANGE), ("numpy_sgd", "NumPy, SGD", BLUE)):
        y = [100 * v for v in res[key]["val_acc"]]
        ax.plot(range(1, 6), y, color=color, lw=2, marker="o", ms=6)
        ax.annotate(f"{name}\n{y[-1]:.1f}%", (5, y[-1]), xytext=(10, 0), textcoords="offset points", va="center")
    ax.set(xlabel="epoch", ylabel="validation accuracy (%)", xticks=range(1, 6), xlim=(0.8, 6.1), ylim=(65, 95),
           title="Same architecture, 5 epochs, 20 classes")
    ax.grid(axis="y", color=GRID)
    save(fig, "01-cnn-from-scratch/figures/val_accuracy.png")


def lab2():
    names = [("baseline", "baseline (U-Net, L1, Adam)"), ("l2_loss", "L2 loss"),
             ("logmse_loss", "log-MSE loss"), ("l2_logmse", "L2 + log-MSE"), ("global_fc", "global feature branch"),
             ("adamw_wd0.05", "AdamW, weight decay 0.05"), ("ema", "EMA"), ("aug_bright", "EMA + brightness"),
             ("aug_contrast", "EMA + contrast"), ("aug_crop", "EMA + random crop"),
             ("final", "EMA + random crop, 50 epochs (final)")]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for i, (run, label) in enumerate(names):
        r = read(f"02-colorization/runs/{run}/results.json")
        ax.plot(r["val_psnr"], i, "o", ms=8, color=BLUE, label="validation" if i == 0 else None)
        ax.plot(r["test_psnr"], i, "o", ms=8, color=ORANGE, label="public test" if i == 0 else None)
    base = read("02-colorization/runs/baseline/results.json")["val_psnr"]
    ax.axvspan(base - 0.05, base + 0.05, color=GRID, zorder=0)
    ax.set_yticks(range(len(names)), [n for _, n in names])
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set(xlabel="PSNR in dB (grey band: baseline ± 0.05, too close to call)")
    ax.set_title("One run per setting. All-grey output: 23.67 val, 23.49 test", pad=22)
    ax.legend(loc="lower left", ncols=2, bbox_to_anchor=(0, 0.98))
    ax.grid(axis="x", color=GRID)
    save(fig, "02-colorization/figures/ablation.png")


def lab3():
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    training = ["ending only", "+ warmup, cosine", "+ loss on all sentences"]
    models = [("M1", "base", GREY), ("M2", "weight tying", BLUE), ("M3", "tying + ending adapter", ORANGE)]
    for m, (key, name, color) in enumerate(models):
        y = [read(f"03-story-transformer/experiments/{key}T{t}/run.json")["results"]["val_ending_ppl"] for t in (1, 2, 3)]
        xs = [t + (m - 1) * 0.24 for t in range(3)]
        ax.bar(xs, y, width=0.22, color=color, label=name)
        for x, v in zip(xs, y):
            ax.text(x, v + 0.4, f"{v:.1f}", ha="center", fontsize=9)
    ax.set_xticks(range(3), training)
    ax.set(ylabel="validation PPL (lower is better)", ylim=(0, 31))
    ax.set_title("10 epochs, one seed. Training changes add up from left to right", pad=22)
    ax.legend(ncols=3, loc="lower left", bbox_to_anchor=(0, 0.99))
    ax.grid(axis="y", color=GRID)
    save(fig, "03-story-transformer/figures/ablation.png")


def lab4():
    english = {
        "M1": "course baseline FCN", "M2": "class-weighted loss", "M3": "+ skip connections", "M4": "skip + class weights",
        "R1": "scale 0.75 to 2.0", "R2": "log-uniform scale", "R3": "+ Dice loss", "R4": "+ input x1.5",
        "D1": "switch to DeepLab v3+", "D2": "weight decay 0.01", "D3": "weight decay 0.05", "D4": "+ shared ASPP kernel",
        "D5": "DropBlock", "D6": "CutMix", "D7": "label smoothing", "D8": "+ input x1.5", "A1": "ASPP rates 5/9/14",
        "A2": "+ object paste", "A3": "+ residual encoder (final)"}
    rows = collect()
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    for i, r in enumerate(rows):
        kept = r["verdict"] != "退回"
        color = BLUE if kept else GREY
        ax.plot(r["seeds"], [i] * 3, "o", ms=5, color=color, alpha=0.45, mec="none")
        ax.plot(r["mean"], i, "o" if kept else "X", ms=9, color=color, mec="white")
        ax.text(0.722, i, f"{r['mean']:.3f}", va="center", ha="right", fontsize=9, color=INK if kept else INK2)
    ax.plot([], [], "o", ms=9, color=BLUE, label="kept")
    ax.plot([], [], "X", ms=9, color=GREY, label="rejected")
    ax.plot([], [], "o", ms=5, color=INK2, alpha=0.45, label="single seed")
    ax.set_yticks(range(len(rows)), [f"{r['name']}  {english[r['name']]}" for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set(xlabel="validation mIoU (mean of 3 seeds, higher is better)", xlim=(0.51, 0.724))
    ax.set_title("19 settings, all scored on the same 98 validation images", pad=22)
    ax.legend(ncols=3, loc="lower left", bbox_to_anchor=(0, 0.99))
    ax.grid(axis="x", color=GRID)
    save(fig, "04-segmentation/figures/miou_progress.png")


def drawings():
    """架構圖由各 lab 自己的程式畫。"""
    subprocess.run([sys.executable, str(ROOT / "04-segmentation/analysis/arch_figure.py")], check=True)
    subprocess.run([sys.executable, str(ROOT / "05-llm-compression/arch3d.py"),
                    str(ROOT / "05-llm-compression/figures/compressed_model.png")], check=True)


if __name__ == "__main__":
    for draw in (lab1, lab2, lab3, lab4, drawings):
        draw()
