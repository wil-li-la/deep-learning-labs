"""How many label pixels does the baseline's BILINEAR label resize corrupt?

Compares lab.resize(..., BILINEAR) with NEAREST on every 5th train label at a random scale in [0.75, 1.25]
(the same range train_tf uses). Usage: python analysis/label_resize_check.py
"""
import os, random
from pathlib import Path
import numpy as np
from PIL import Image

CL = ["Sky", "Building", "Pole", "Road", "Sidewalk", "Tree", "SignSymbol", "Fence", "Car", "Pedestrian", "Bicyclist", "void"]
d = Path(__file__).resolve().parent.parent / "data/train/labels"
random.seed(0)
files = sorted(os.listdir(d))[::5]
wrong, tot, newc, changed, allpx = np.zeros(12), np.zeros(12), np.zeros(12), 0, 0
for f in files:
    lab = Image.open(d / f); W, H = lab.size
    s = random.uniform(0.75, 1.25); size = (int(W * s), int(H * s))
    b = np.asarray(lab.resize(size, Image.BILINEAR)).astype(int)
    n = np.asarray(lab.resize(size, Image.NEAREST)).astype(int)
    for c in range(12):
        m = n == c; tot[c] += m.sum(); wrong[c] += (b[m] != c).sum()
    newc += np.bincount(b[b != n], minlength=12)[:12]  # 內插出來的類別編號
    changed += (b != n).sum(); allpx += b.size
print(f"{len(files)} labels; pixels whose class changes: {changed / allpx * 100:.2f}%")
for c in range(12):
    print(f"{CL[c]:<11s} {wrong[c] / max(tot[c], 1) * 100:5.1f}% of its pixels relabelled   "
          f"{newc[c] / newc.sum() * 100:5.1f}% of the wrong ids written")
