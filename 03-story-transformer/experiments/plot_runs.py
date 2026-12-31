"""Draw learning curves from experiments/*/run.json.

Writes experiments/<run_id>/curves.png (train loss, val ending loss, val ending PPL)
and experiments/compare.png (val ending PPL per epoch, all causal runs overlaid).

Usage: python experiments/plot_runs.py     (needs matplotlib)
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 不開視窗，直接存檔
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def load_runs():
    runs = []
    for path in sorted(ROOT.glob("*/run.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        run["_dir"] = path.parent
        if run.get("results", {}).get("history") and run["results"]["history"][0].get("train_loss") is not None:
            runs.append(run)
    return runs


def plot_one(run):
    hist = run["results"]["history"]
    epochs = [h["epoch"] for h in hist]
    best = run["model"].get("selected_epoch")
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
    specs = [("train_loss", f"Train loss ({run['training']['train_objective']})"),
             ("val_ending_loss", "Validation ending loss"),
             ("val_ending_ppl", "Validation ending PPL")]
    for ax, (key, title) in zip(axes, specs):
        ax.plot(epochs, [h[key] for h in hist])
        if best and key != "train_loss":
            ax.axvline(best, color="tab:orange", linestyle="--", linewidth=1, label=f"selected epoch {best}")
            ax.legend(fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
    # 標題只放 run_id：matplotlib 預設字型沒有中文，描述請看 run.json
    fig.suptitle(run["run_id"], fontsize=10)
    fig.tight_layout()
    fig.savefig(run["_dir"] / "curves.png", dpi=130)
    plt.close(fig)


def plot_compare(runs, roles=("ablation",), out="compare.png", title="Validation ending PPL (star = selected checkpoint)"):
    # no-mask 的 PPL 趨近 1（偷看答案），放進同一張會把其他曲線壓扁，所以不畫；
    # 最終模型搜尋的 run 另外畫一張，避免 ablation 圖太亂
    causal = [r for r in runs if r.get("role", "ablation") in roles]
    if not causal:
        return
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for run in causal:
        hist = run["results"]["history"]
        line, = ax.plot([h["epoch"] for h in hist], [h["val_ending_ppl"] for h in hist], marker="o", markersize=3, label=run["run_id"])
        best = run["model"].get("selected_epoch")
        if best:
            ax.plot([best], [hist[best - 1]["val_ending_ppl"]], marker="*", markersize=12, color=line.get_color())
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation ending PPL")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / out, dpi=130)
    plt.close(fig)


def main():
    runs = load_runs()
    for run in runs:
        plot_one(run)
        print("wrote", (run["_dir"] / "curves.png").relative_to(ROOT.parent))
    plot_compare(runs)
    print("wrote experiments/compare.png")
    # 最終模型搜尋：放 M2T3、M3T3 當參考線
    ref = [r for r in runs if r.get("run_id") in ("M2T3", "M3T3")]
    final = [r for r in runs if r.get("role") == "final_search"]
    if final:
        plot_compare([dict(r, role="final_search") for r in ref] + final, roles=("final_search",),
                     out="final_search.png", title="Final model search: val ending PPL")
        print("wrote experiments/final_search.png")


if __name__ == "__main__":
    main()
