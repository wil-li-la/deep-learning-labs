"""從 runs/*/history.json 重算 README 的 mIoU 表（3 個 seed 的平均 ± 樣本標準差），不需要資料和 GPU。

用法：python summarize_runs.py
"""
import json
from pathlib import Path
from statistics import mean, stdev

RUNS = Path(__file__).resolve().parent / "runs"

# (名稱, runs/ 裡的資料夾前綴, 這一輪改了什麼, 以哪一輪為基礎, 結果)。前綴後面接 _s0.._s2
ROUNDS = [
    ("M1", "M1", "課程 baseline FCN（修正 label 縮放、改用 mIoU 選 epoch）", "", "基準"),
    ("M2", "M2", "類別加權的 cross entropy", "M1", "退回"),
    ("M3", "M3", "加 FCN-8s 跳接", "M1", "保留"),
    ("M4", "M4", "跳接 + 類別加權", "M1", "退回"),
    ("R1", "R1", "隨機縮放範圍改 0.75 到 2.0", "M3", "退回"),
    ("R2", "R2log", "隨機縮放改成對數均勻 0.5 到 2.0", "M3", "退回"),
    ("R3", "R2b", "cross entropy + Dice loss", "M3", "保留"),
    ("R4", "R4", "輸入放大 1.5 倍", "R3", "保留"),
    ("D1", "T3_dlv3p", "架構換成 DeepLab v3+", "R3", "保留"),
    ("D2", "T3_wd01", "AdamW weight decay 0.01", "D1", "退回"),
    ("D3", "T3_wd05", "AdamW weight decay 0.05", "D1", "退回"),
    ("D4", "T3_ksac", "ASPP 三個分支共用卷積核（KSAC）", "D1", "保留"),
    ("D5", "T3_db", "DropBlock", "D4", "退回"),
    ("D6", "T3_cutmix", "CutMix", "D4", "退回"),
    ("D7", "T3_ls", "label smoothing 0.1", "D4", "退回"),
    ("D8", "T3_ksac_x15", "輸入放大 1.5 倍", "D4", "保留"),
    ("A1", "A1_r5914", "ASPP 擴張率 3/6/9 改 5/9/14", "D8", "退回"),
    ("A2", "A2_objpaste", "只貼物件像素的資料增強", "D8", "保留"),
    ("A3", "A3_res", "encoder 加殘差連接（最終模型）", "A2", "保留"),
]


def collect():
    rows = []
    for name, prefix, change, base, verdict in ROUNDS:
        runs = [json.loads((RUNS / f"{prefix}_s{s}" / "history.json").read_text(encoding="utf-8")) for s in range(3)]
        seeds = [r["selected_val_miou"] for r in runs]
        rows.append(dict(name=name, change=change, base=base, verdict=verdict, seeds=seeds,
                         mean=mean(seeds), std=stdev(seeds), params=runs[0]["n_params"]))
    return rows


def main():
    print("| 實驗 | 改了什麼 | 基礎 | val mIoU | 參數量 | 結果 |\n|---|---|---|---|---|---|")
    for r in collect():
        print(f"| {r['name']} | {r['change']} | {r['base']} | {r['mean']:.4f} ± {r['std']:.4f} "
              f"| {r['params']:,} | {r['verdict']} |")


if __name__ == "__main__":
    main()
