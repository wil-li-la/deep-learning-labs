"""Collect experiments/*/run.json and print the report tables as Markdown.

Usage:  python experiments/summarize.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_runs():
    runs = []
    for path in sorted(ROOT.glob("*/run.json")):
        with path.open(encoding="utf-8") as f:
            run = json.load(f)
        run["_dir"] = path.parent.name
        runs.append(run)
    return runs


def fmt_result(run):
    res = run.get("results", {})
    loss, ppl = res.get("val_ending_loss"), res.get("val_ending_ppl")
    if loss is None or ppl is None:
        return "-"
    return f"{loss:.4f} / {ppl:.2f}"


def fmt_params(run):
    n = run.get("model", {}).get("n_params")
    return f"{n:,}" if isinstance(n, int) else "-"


def main():
    runs = load_runs()
    if not runs:
        raise SystemExit("no experiments/*/run.json found")

    print("## All runs\n")
    print("| run | role | params | val loss / PPL | public PPL | epoch | description |")
    print("|---|---|---|---|---|---|---|")
    for r in runs:
        pub = r.get("results", {}).get("public_test_ending_ppl")
        ep = r.get("model", {}).get("selected_epoch")
        print(f"| {r.get('run_id', r['_dir'])} | {r.get('role', '-')} | {fmt_params(r)} | {fmt_result(r)} | "
              f"{'-' if pub is None else f'{pub:.2f}'} | {'-' if ep is None else ep} | {r.get('description', '')} |")

    cells = {}
    for r in runs:
        cell = r.get("ablation_cell") or {}
        if r.get("role") == "ablation" and cell.get("model") and cell.get("training"):
            cells[(cell["model"], cell["training"])] = r

    print("\n## Ablation (val ending loss / PPL)\n")
    print("| | T1 baseline | T2 | T3 |")
    print("|---|---|---|---|")
    for m in ("M1", "M2", "M3"):
        row = [fmt_result(cells[(m, t)]) if (m, t) in cells else "-" for t in ("T1", "T2", "T3")]
        label = "M1 baseline" if m == "M1" else m
        print(f"| {label} | " + " | ".join(row) + " |")

    print("\n## Causal mask study\n")
    print("| Variant | Params | Val loss / PPL |")
    print("|---|---|---|")
    base = cells.get(("M1", "T1"))
    nomask = [r for r in runs if r.get("role") == "causal_mask_no_mask"]
    if base:
        print(f"| Causal baseline | {fmt_params(base)} | {fmt_result(base)} |")
    for r in nomask:
        print(f"| Trained without causal mask | {fmt_params(r)} | {fmt_result(r)} |")
    if not base and not nomask:
        print("| - | - | - |")


if __name__ == "__main__":
    main()
