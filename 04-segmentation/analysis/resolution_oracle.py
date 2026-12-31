"""Upper bound of a model that predicts at stride s and bilinearly upsamples (like the TA FCN).

Take the *ground truth* val labels, average their one-hot maps over s×s blocks (= a perfect
prediction at stride s), upsample bilinearly to 480×360, argmax, and score with the course-provided SegMetric.
Usage: python analysis/resolution_oracle.py
"""
import os, sys
from pathlib import Path
LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB)); os.chdir(LAB)
import torch, torch.nn.functional as F
from utils.dataset import CamVid, CLASSES, NUM_CLASSES, IGNORE_INDEX
from utils.metric import SegMetric

ds = CamVid("data", "val")
ys = torch.stack([ds[i][1] for i in range(len(ds))])                      # [N,H,W]
valid = (ys != IGNORE_INDEX)
onehot = F.one_hot(ys.clamp(max=NUM_CLASSES - 1), NUM_CLASSES).permute(0, 3, 1, 2).float()
onehot = onehot * valid[:, None]                                           # void 不投票
print(f"{'stride':>6} " + " ".join(f"{c[:6]:>6}" for c in CLASSES) + "   mIoU")
for s in [32, 16, 8, 4, 1]:
    if s == 1:
        p = ys.clamp(max=NUM_CLASSES - 1)
    else:
        low = F.avg_pool2d(onehot, s, ceil_mode=True)                     # 完美的 1/s 預測
        p = F.interpolate(low, size=ys.shape[-2:], mode="bilinear", align_corners=False).argmax(1)
    m = SegMetric(); m.update(p, ys)
    print(f"{'1/'+str(s):>6} " + " ".join(f"{v:6.3f}" for v in m.iou()) + f"  {m.miou():.3f}")
