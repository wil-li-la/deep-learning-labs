# 把 runs/*/results.json 整理成一張 ablation 總表 -> runs/ablation.md
# 用法：python3 runs/make_table.py（每跑完一個新實驗就重跑一次）
import json
from pathlib import Path

RUNS = Path(__file__).parent
rows = [json.load(open(p)) for p in sorted(RUNS.glob("*/results.json"))]
base = next(r for r in rows if r["exp"] == "baseline")
# baseline 排第一，其他照名字排
rows = [base] + [r for r in rows if r["exp"] != "baseline"]

lines = [
    "| 實驗 | 改了什麼 | val PSNR (dB) | vs baseline | val chroma | test PSNR (dB) | best epoch |",
    "|---|---|---|---|---|---|---|",
    "| grey | ab = 0（全灰） | 23.67 | | 0.00 | 23.49 | |",   # 作業給的灰階 baseline
]
for r in rows:
    diff = "" if r is base else f"{r['val_psnr'] - base['val_psnr']:+.3f}"
    lines.append(f"| {r['exp']} | {r.get('change', '（沒記錄）')} | {r['val_psnr']:.3f} | {diff} | "
                 f"{r['val_chroma']:.2f} | {r['test_psnr']:.3f} | {r['best_epoch']} |")

lines += ["", "每個 epoch 之間的 val 大約會跳 ±0.2 dB，而且每個實驗都只跑一次，差距小於 0.05 dB 不能算數。"]
(RUNS / "ablation.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
