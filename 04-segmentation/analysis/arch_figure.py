"""Pseudo-3D architecture diagram of the final model, PlotNeuralNet style:
block height / depth ~ feature-map size (H / W), thickness ~ log2(channels). Shapes are the real ones of
build_model() on a 360x480 input (×1.5 inside forward → 540x720).
Usage: python analysis/arch_figure.py → figures/architecture.png
"""
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch
from matplotlib.colors import to_rgb

OUT = Path(__file__).resolve().parent.parent / "figures" / "architecture.png"
ENC, DIL, ASPP, DEC, IO = "#9ecae1", "#4292c6", "#fdae6b", "#a1d99b", "#d9d9d9"
KX, KY = 0.55, 0.32          # oblique projection of the depth axis


def shade(c, f):
    c = np.array(to_rgb(c)); return tuple(np.clip(c * f, 0, 1)) if f < 1 else tuple(c + (1 - c) * (f - 1))


def box(ax, x, H, W, ch, color, y0=0.0):
    """front face: thickness t (channels) × height h (H); depth d (W) drawn obliquely. Returns geometry."""
    h = 2.6 * (H / 540) ** 0.5
    d = 1.3 * (W / 720) ** 0.5
    t = 0.14 * np.log2(ch) + 0.08
    y = y0 - h / 2
    dx, dy = d * KX, d * KY
    ax.add_patch(Polygon([(x, y), (x + t, y), (x + t, y + h), (x, y + h)], fc=color, ec="k", lw=0.4))
    ax.add_patch(Polygon([(x, y + h), (x + t, y + h), (x + t + dx, y + h + dy), (x + dx, y + h + dy)],
                         fc=shade(color, 1.35), ec="k", lw=0.4))
    ax.add_patch(Polygon([(x + t, y), (x + t + dx, y + dy), (x + t + dx, y + h + dy), (x + t, y + h)],
                         fc=shade(color, 0.8), ec="k", lw=0.4))
    return dict(x=x, t=t, h=h, d=d, top=y + h + dy, bot=y, right=x + t + dx, mid=x + (t + dx) / 2)


def arrow(ax, x0, x1, y=0.0, **kw):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=6, lw=0.6, color="k", **kw))


plt.rcParams.update({"font.size": 6.5})
fig, ax = plt.subplots(figsize=(6.4, 2.6))
GAP = 0.9
LY = -1.55   # label row under the blocks
blocks = [  # name, ch, H, W, color, label under the block
    ("Input", 3, 540, 720, IO, "Input ×1.5\n540×720"),
    ("Stage 1", 24, 270, 360, ENC, "Stage 1\n24, /2"),
    ("Stage 2", 48, 135, 180, ENC, "Stage 2\n48, /4"),
    ("Stage 3", 96, 67, 90, ENC, "Stage 3\n96, /8"),
    ("Stage 4", 192, 33, 45, ENC, "Stage 4\n192, /16"),
    ("Stage 5", 384, 33, 45, DIL, "Stage 5\n384, /16\ndilation 2"),
]
x, geo = 0.0, {}
for i, (name, ch, H, W, col, lab) in enumerate(blocks):
    g = box(ax, x, H, W, ch, col); geo[name] = g
    ax.text(g["mid"], LY, lab, ha="center", va="top", fontsize=6.3)
    nx = g["right"] + GAP
    if i < len(blocks) - 1:
        arrow(ax, g["right"] + 0.05, nx - 0.05)
    x = nx

# ASPP: 5 parallel branches (1x1, rates 3/6/9 sharing one kernel = KSAC, image pooling) -> 1x1 projection
branch_y = np.linspace(0.95, -0.95, 5)
names = ["1×1", "r3", "r6", "r9", "pool"]
xa = x - GAP + 0.55
for yb, nm in zip(branch_y, names):
    col = shade(ASPP, 0.9) if nm in ("r3", "r6", "r9") else ASPP
    ax.add_patch(Polygon([(xa, yb - 0.16), (xa + 0.65, yb - 0.16), (xa + 0.65, yb + 0.16), (xa, yb + 0.16)],
                         fc=col, ec="k", lw=0.4))
    ax.text(xa + 0.325, yb, nm, ha="center", va="center", fontsize=5)
    ax.plot([xa - 0.35, xa], [0, yb], lw=0.4, color="0.35")
    ax.plot([xa + 0.65, xa + 1.05], [yb, 0], lw=0.4, color="0.35")
g = box(ax, xa + 1.05, 33, 45, 192, ASPP); geo["aspp"] = g
ax.text(xa + 0.325, 1.2, "r3/6/9 share\none kernel", ha="center", va="bottom", fontsize=5.8)
ax.text((xa + g["right"]) / 2, LY, "ASPP (KSAC)\n192, /16", ha="center", va="top", fontsize=6.3)
x = g["right"] + GAP
arrow(ax, g["right"] + 0.05, x - 0.05)
ax.text((g["right"] + x) / 2, 0.1, "×4", ha="center", va="bottom", fontsize=6)

# decoder: concat with the stride-4 skip, 2 separable 3x3 -> 128 ch at /4
g = box(ax, x, 135, 180, 128, DEC); geo["dec"] = g
ax.text(g["mid"], LY, "Decoder\n128, /4", ha="center", va="top", fontsize=6.3)
x2 = g["right"] + GAP
arrow(ax, g["right"] + 0.05, x2 - 0.05)
ax.text((g["right"] + x2) / 2, 0.1, "×4", ha="center", va="bottom", fontsize=6)
g2 = box(ax, x2, 360, 480, 11, IO)
ax.text(g2["mid"], LY, "Output\n11\n360×480", ha="center", va="top", fontsize=6.3)

# skip connection above the blocks: stage 2 -> 1x1 conv (48 ch) -> decoder
s2, dec = geo["Stage 2"], geo["dec"]
ys = 2.2
ax.plot([s2["mid"], s2["mid"], dec["mid"]], [s2["top"] + 0.1, ys, ys], color="#238b45", lw=0.8)
ax.add_patch(FancyArrowPatch((dec["mid"], ys), (dec["mid"], dec["top"] + 0.05), arrowstyle="-|>",
                             mutation_scale=7, lw=0.8, color="#238b45"))
ax.text((s2["mid"] + dec["mid"]) / 2, ys + 0.07, "skip connection: stride-4 features → 1×1 conv (48 ch) → concat",
        ha="center", va="bottom", fontsize=6.3, color="#238b45")

from matplotlib.patches import Patch
fig.legend([Patch(fc=c, ec="k", lw=0.3) for c in (ENC, DIL, ASPP, DEC)],
           ["residual stage + max-pool", "residual stage, dilated (no pool)", "ASPP", "decoder"],
           loc="lower center", ncol=4, frameon=False, fontsize=6.3, handlelength=1.2, bbox_to_anchor=(0.5, 0.1))
ax.text(x2 + 1.5, 2.65, "labels: channels, /stride (vs the 540×720 input)", ha="right", va="bottom", fontsize=6, color="0.35")
ax.set_xlim(-0.3, x2 + 1.6); ax.set_ylim(-2.45, 2.9); ax.set_aspect("equal"); ax.axis("off")
plt.savefig(OUT, dpi=300, bbox_inches="tight", pad_inches=0.03)
print("ok", OUT)
