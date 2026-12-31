"""Variants of the course SmallFCN used in the experiments, plus the input-scale wrapper.
ConvBlock and SmallFCN are the course (TA) baseline, copied verbatim; the skip connections and the input-scale wrapper are additions.

ta       : TA SmallFCN unchanged (prediction at stride 32, one bilinear ×32 upsample)
ta_skip  : same encoder + FCN-8s skips: 1×1 conv on the stride-16 and stride-8 encoder
           features, add to the 2× bilinearly upsampled coarser score map, then bilinear ×8 to full size.
           No extra decoder blocks; skip convs zero-initialised as in FCN, so training starts from M1's function.
"""
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 11


# ---- 助教寫的 SmallFCN（課程起始碼，原封不動，當作比較的基準）----
class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class SmallFCN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, base=24):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.stages = nn.ModuleList([ConvBlock(3, c[0])] + [ConvBlock(c[i], c[i + 1]) for i in range(4)])
        self.head = nn.Sequential(
            nn.Conv2d(c[4], c[4], 3, padding=1, bias=False), nn.BatchNorm2d(c[4]), nn.ReLU(inplace=True),
            nn.Conv2d(c[4], num_classes, 1))

    def forward(self, x):
        H, W = x.shape[-2:]
        x = (x - 0.5) / 0.5
        for stage in self.stages:
            x = F.max_pool2d(stage(x), 2)
        x = self.head(x)
        return F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)


class SmallFCNSkip(SmallFCN):
    def __init__(self, num_classes=NUM_CLASSES, base=24):
        super().__init__(num_classes, base)
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.score8 = nn.Conv2d(c[2], num_classes, 1)    # stage 3 output, stride 8
        self.score16 = nn.Conv2d(c[3], num_classes, 1)   # stage 4 output, stride 16
        for m in (self.score8, self.score16):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x):
        H, W = x.shape[-2:]
        x = (x - 0.5) / 0.5
        feats = []
        for stage in self.stages:
            x = F.max_pool2d(stage(x), 2)
            feats.append(x)                                # strides 2, 4, 8, 16, 32
        y = self.head(x)                                   # stride 32 scores
        y = F.interpolate(y, size=feats[3].shape[-2:], mode="bilinear", align_corners=False) + self.score16(feats[3])
        y = F.interpolate(y, size=feats[2].shape[-2:], mode="bilinear", align_corners=False) + self.score8(feats[2])
        return F.interpolate(y, size=(H, W), mode="bilinear", align_corners=False)


class InputScale(nn.Module):
    """實驗 R4：在 forward 內把輸入放大 s 倍再送進網路，輸出縮回原尺寸（參數不變，只改輸入尺度）。"""
    def __init__(self, net, s):
        super().__init__()
        self.net, self.s = net, s

    def forward(self, x):
        H, W = x.shape[-2:]
        y = self.net(F.interpolate(x, scale_factor=self.s, mode="bilinear", align_corners=False))
        return F.interpolate(y, size=(H, W), mode="bilinear", align_corners=False)


def build(name, input_scale=1.0):
    if name.startswith("deeplab"):  # 模型定義在 model/network.py
        from model.network import DeepLabV3Plus
        kw = {"rates": (5, 9, 14)} if "r5914" in name else {}      # auto-research A1：rate 配合 ×1.5 放大
        net = DeepLabV3Plus(ksac="ksac" in name, dropblock="db" in name, residual="res" in name, **kw)
    else:
        net = {"ta": SmallFCN, "ta_skip": SmallFCNSkip}[name]()
    return net if input_scale == 1.0 else InputScale(net, input_scale)
