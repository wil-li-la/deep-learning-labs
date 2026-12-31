"""
CamVid 語意分割模型。介面由課程規定：
    build_model() -> nn.Module
    model(x): x [B, 3, 360, 480] in [0, 1]  ->  logits [B, 11, 360, 480]

最終版 = 實驗 A3：DeepLab v3+ 風格的小型網路，從頭訓練，3,221,179 個參數。
    input   : forward 內先把輸入放大 1.5 倍（實驗 R4、D8：小物件需要更細的解析度）。
    encoder : 5 個殘差 conv stage（24-48-96-192-384，ResNet 式捷徑，A3）。前 4 個 stage 後接 max-pool，
              第 5 個 stage 改用 dilation 2、不再 pool → output stride 16（課程版是 32）。
    ASPP    : 1×1 分支 + 三個共用 kernel 的 separable 3×3（KSAC，rate 3/6/9）
              + 全域平均池化分支，投影到 192 通道。
    decoder : stride 4 的淺層特徵（stage 2）以 1×1 conv 壓成 48 通道，與放大 4 倍的 ASPP 輸出 concat，
              兩層 separable 3×3（128 通道）→ 1×1 分類 → bilinear 放大（DeepLab v3+）。
    （DropBlock、ASPP-only 等選項保留在程式中，對應 D 系列實驗；build_model() 只回傳最終設定。）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 11


def conv_bn_relu(cin, cout, k=3, dilation=1, groups=1):
    """Conv → BN → ReLU；padding 隨 dilation 調整，維持特徵圖大小。"""
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=dilation * (k // 2), dilation=dilation, groups=groups, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def sep_conv(cin, cout, dilation=1):
    """Depthwise-separable 3×3（DeepLab v3+ 用來省參數）：逐通道 3×3 + 1×1 混合通道。"""
    return nn.Sequential(conv_bn_relu(cin, cin, 3, dilation, groups=cin), conv_bn_relu(cin, cout, 1))


class DropBlock2d(nn.Module):
    """DropBlock：在特徵圖上整塊（block_size×block_size）歸零，
    比逐點的 Dropout 更適合卷積層。drop_prob 由訓練程式依進度線性調高；eval 時不作用。"""

    def __init__(self, block_size=5):
        super().__init__()
        self.block_size = block_size
        self.drop_prob = 0.0

    def forward(self, x):
        if not self.training or self.drop_prob <= 0:
            return x
        N, C, H, W = x.shape
        bs = min(self.block_size, H, W)
        # gamma：讓「被丟掉的像素比例」≈ drop_prob（DropBlock 論文的換算）
        gamma = self.drop_prob / (bs * bs) * (H * W) / ((H - bs + 1) * (W - bs + 1))
        seeds = (torch.rand(N, C, H, W, device=x.device) < gamma).float()
        mask = 1 - F.max_pool2d(seeds, bs, stride=1, padding=bs // 2)[..., :H, :W]   # 種子擴張成整塊
        return x * mask * (mask.numel() / mask.sum().clamp(min=1.0))                  # 保持期望值不變


class ConvBlock(nn.Module):
    """兩層 3×3 conv（與 課程 baseline 相同的 stage 結構，可指定 dilation）。
    residual=True：第二層 conv 後先加上捷徑（通道不同時用 1×1 conv + BN 投影）再 ReLU（ResNet 式）。"""

    def __init__(self, cin, cout, dilation=1, residual=False):
        super().__init__()
        self.residual = residual
        if residual:
            self.net = nn.Sequential(
                conv_bn_relu(cin, cout, 3, dilation),
                nn.Conv2d(cout, cout, 3, padding=dilation, dilation=dilation, bias=False), nn.BatchNorm2d(cout))
            self.proj = (nn.Identity() if cin == cout else
                         nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout)))
        else:
            self.net = nn.Sequential(conv_bn_relu(cin, cout, 3, dilation), conv_bn_relu(cout, cout, 3, dilation))

    def forward(self, x):
        if self.residual:
            return F.relu(self.net(x) + self.proj(x))
        return self.net(x)


class SharedAtrous(nn.Module):
    """KSAC：所有擴張率共用同一組 depthwise-separable kernel，每個擴張率各自一個 BN。
    同一組權重必須在 rate 3/6/9 都適用 → 濾波器要描述「與尺度無關」的特徵，減少只為訓練圖服務的容量。"""

    def __init__(self, cin, cout, rates):
        super().__init__()
        self.rates = rates
        self.dw = nn.Parameter(torch.empty(cin, 1, 3, 3))       # 共用的逐通道 3×3
        self.pw = nn.Parameter(torch.empty(cout, cin, 1, 1))    # 共用的 1×1
        nn.init.kaiming_normal_(self.dw, nonlinearity="relu"); nn.init.kaiming_normal_(self.pw, nonlinearity="relu")
        self.bn_dw = nn.ModuleList([nn.BatchNorm2d(cin) for _ in rates])
        self.bn_pw = nn.ModuleList([nn.BatchNorm2d(cout) for _ in rates])

    def forward(self, x):
        outs = []
        for r, b1, b2 in zip(self.rates, self.bn_dw, self.bn_pw):
            y = F.relu(b1(F.conv2d(x, self.dw, padding=r, dilation=r, groups=x.shape[1])))
            outs.append(F.relu(b2(F.conv2d(y, self.pw))))
        return outs


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling：平行看多種感受野 + 全域 context。
    shared=True 時三個擴張率共用 kernel（KSAC），其餘分支不變。"""

    def __init__(self, cin, cout, rates=(3, 6, 9), shared=False):
        super().__init__()
        self.shared = shared
        self.branch1x1 = conv_bn_relu(cin, cout, 1)
        if shared:
            self.atrous = SharedAtrous(cin, cout, rates)
        else:
            self.atrous = nn.ModuleList([sep_conv(cin, cout, r) for r in rates])
        self.image_pool = conv_bn_relu(cin, cout, 1)          # 全域平均池化分支（v3 的 image-level feature）
        self.project = conv_bn_relu(cout * (len(rates) + 2), cout, 1)

    def forward(self, x):
        atrous = self.atrous(x) if self.shared else [b(x) for b in self.atrous]
        outs = [self.branch1x1(x)] + atrous
        g = self.image_pool(F.adaptive_avg_pool2d(x, 1))
        outs.append(F.interpolate(g, size=x.shape[-2:], mode="bilinear", align_corners=False))
        return self.project(torch.cat(outs, 1))


class DeepLabV3Plus(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, base=24, aspp_ch=192, low_ch=48, dec_ch=128, rates=(3, 6, 9), ksac=False,
                 dropblock=False, residual=False, input_scale=1.0):
        super().__init__()
        self.input_scale = input_scale
        c = [base, base * 2, base * 4, base * 8, base * 16]
        # stage 1–4：conv 後 max-pool（stride 2, 4, 8, 16）；stage 5：dilation 2、不 pool（維持 stride 16）
        self.stages = nn.ModuleList([ConvBlock(3, c[0], residual=residual)] +
                                    [ConvBlock(c[i], c[i + 1], residual=residual) for i in range(3)])
        self.stage5 = ConvBlock(c[3], c[4], dilation=2, residual=residual)
        self.aspp = ASPP(c[4], aspp_ch, rates, shared=ksac)
        # DropBlock 放在深層特徵（stage 4 輸出、stage 5 輸出），過擬合的容量主要在這裡；無參數
        self.drop4 = DropBlock2d(5) if dropblock else nn.Identity()
        self.drop5 = DropBlock2d(5) if dropblock else nn.Identity()
        self.low_proj = conv_bn_relu(c[1], low_ch, 1)          # skip：stride 4 的淺層特徵
        self.decoder = nn.Sequential(sep_conv(aspp_ch + low_ch, dec_ch), sep_conv(dec_ch, dec_ch))
        self.classifier = nn.Conv2d(dec_ch, num_classes, 1)

    def forward(self, x):
        H0, W0 = x.shape[-2:]
        if self.input_scale != 1.0:                             # 輸入放大（與訓練時相同的兩段式內插）
            x = F.interpolate(x, scale_factor=self.input_scale, mode="bilinear", align_corners=False)
        y = self._forward_core(x)
        if y.shape[-2:] != (H0, W0):
            y = F.interpolate(y, size=(H0, W0), mode="bilinear", align_corners=False)
        return y

    def _forward_core(self, x):
        H, W = x.shape[-2:]
        x = (x - 0.5) / 0.5                                     # 與 課程 baseline 相同的輸入正規化
        feats = []
        for stage in self.stages:
            x = F.max_pool2d(stage(x), 2)
            feats.append(x)                                     # stride 2, 4, 8, 16
        x = self.drop4(x)                                       # stage 4 輸出（stride 16）
        x = self.aspp(self.drop5(self.stage5(x)))               # stride 16
        low = feats[1]                                          # stride 4
        x = F.interpolate(x, size=low.shape[-2:], mode="bilinear", align_corners=False)
        x = self.decoder(torch.cat([x, self.low_proj(low)], 1))
        x = self.classifier(x)
        return F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)

    def set_dropblock_progress(self, frac, max_prob=0.1):
        """訓練進度 frac∈[0,1] → drop_prob 由 0 線性升到 max_prob（DropBlock 論文的 linear schedule）。"""
        for m in self.modules():
            if isinstance(m, DropBlock2d):
                m.drop_prob = max_prob * frac


def build_model():
    # 最終模型（A3）：殘差 encoder + KSAC + 輸入放大 1.5 倍
    return DeepLabV3Plus(ksac=True, residual=True, input_scale=1.5)
