"""Isometric 'tower' of the compressed Qwen3-1.7B: 28 decoder-block slabs, each split into its 7 Linear layers
(width proportional to parameters), coloured by the format; embedding / lm_head slabs in grey (fp16, not counted)."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Patch
import matplotlib.colors as mc

OUT = sys.argv[1]
TYPES = [("q", 2048 * 2048, "w4"), ("k", 1024 * 2048, "w4"), ("v", 1024 * 2048, "w3"), ("o", 2048 * 2048, "w4"),
         ("gate", 6144 * 2048, "w4"), ("up", 6144 * 2048, "w4"), ("down", 6144 * 2048, "w4")]
COL = {"w4": "#4C78A8", "w3": "#F58518", "fp16": "#BDBDBD"}
A, B = 0.55, 0.42          # oblique projection: X = x + A*y, Y = z + B*y
D = 2.2                    # depth of a slab
T, GAP = 0.15, 0.06        # slab thickness and vertical gap
W = 10.0                   # width of the Linear part
SEP = 0.35                 # gap between attention and MLP
total = sum(p for _, p, _ in TYPES)


def shade(c, f):
    r, g, b = mc.to_rgb(c)
    return (r * f, g * f, b * f)


def box(ax, x0, x1, z0, z1, color, lw=0.3):
    P = lambda x, y, z: (x + A * y, z + B * y)
    front = [P(x0, 0, z0), P(x1, 0, z0), P(x1, 0, z1), P(x0, 0, z1)]
    right = [P(x1, 0, z0), P(x1, D, z0), P(x1, D, z1), P(x1, 0, z1)]
    top = [P(x0, 0, z1), P(x1, 0, z1), P(x1, D, z1), P(x0, D, z1)]
    for poly, f in ((front, 1.0), (right, 0.72), (top, 1.18)):
        c = tuple(min(1, v) for v in shade(color, f))
        ax.add_patch(Polygon(poly, closed=True, facecolor=c, edgecolor="white", linewidth=lw))


# x extent of every layer type
spans, x = [], 0.0
for i, (name, p, kind) in enumerate(TYPES):
    w = W * p / total
    if name == "gate":
        x += SEP
    spans.append((name, x + 0.03, x + w - 0.03, kind))
    x += w
XMAX = x

fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=250)
z = 0.0
z_first = z
for blk in range(28):
    for name, x0, x1, kind in spans:
        box(ax, x0, x1, z, z + T, COL[kind], lw=0.25)
    z += T + GAP
z_last = z - GAP
ztop = z_last

# layer names above the top decoder slab (on the back edge of the top face)
for name, x0, x1, kind in spans:
    xc = (x0 + x1) / 2 + A * D
    ax.annotate(f"{name}_proj" if name not in ("q", "k", "v", "o") else name,
                xy=((x0 + x1) / 2 + A * D * 0.5, z_last + B * D * 0.5), xytext=(xc, ztop + B * D + 0.45),
                ha="center", va="bottom", fontsize=7, color="#C0504D" if kind == "w3" else "#222222",
                fontweight="bold" if kind == "w3" else "normal",
                arrowprops=dict(arrowstyle="-", lw=0.4, color="#888888"))
ax.text(sum(spans[i][1] + spans[i][2] for i in range(4)) / 8 + A * D, ztop + B * D + 1.15, "Attention",
        ha="center", fontsize=7.5, style="italic")
ax.text(sum(spans[i][1] + spans[i][2] for i in range(4, 7)) / 6 + A * D, ztop + B * D + 1.15, "MLP",
        ha="center", fontsize=7.5, style="italic")

# brace for the 28 blocks
xr = XMAX + A * D + 0.25
ax.annotate("", xy=(xr, z_first + B * D), xytext=(xr, z_last + B * D),
            arrowprops=dict(arrowstyle="<->", lw=0.7, color="#444444"))
ax.text(xr + 0.15, (z_first + z_last) / 2 + B * D, "28 decoder blocks\n= 196 Linear layers\n1.41 B weights\n\n"
        "ratio 0.2552\n4.08 bits / weight\n\nembedding, lm_head,\nnorms: fp16\n(not counted)", va="center", fontsize=7)

ax.legend(handles=[Patch(color=COL["w4"], label="W4 g128, per-group clip   4.125 bit/w   (q k o gate up down)"),
                   Patch(color=COL["w3"], label="W3 g128, per-group clip + AWQ col_scale   3.141 bit/w   (v)"),
                   ],
          loc="upper center", bbox_to_anchor=(0.5, 0.0), fontsize=6.5, frameon=False, ncol=1)
ax.set_xlim(-0.2, XMAX + A * D + 3.0)
ax.set_ylim(-0.2, ztop + B * D + 1.5)
ax.set_aspect("equal")
ax.axis("off")
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.03, facecolor="white")
