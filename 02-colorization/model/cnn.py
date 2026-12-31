"""圖片上色的 U-Net。

類別名稱、預設參數和輸入輸出形狀由課程規定，網路內容是 Claude 依我的要求實作、我再做實驗調整的：
    L_norm  : (B, 1, 32, 32)，亮度 L* / 100
    ab_norm : (B, 2, 32, 32)，預測的 a*b* / 110
"""

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """U-Net 最基本的積木：(conv3x3 -> BN -> ReLU) 做兩次。
    padding=1 所以圖的大小不會變，只有通道數會變。"""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            # 後面接 BN 的話 bias 沒意義（BN 會把平均值減掉），所以 bias=False 省參數
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    """decoder 往上走一層：先放大 2 倍 -> 跟 encoder 同大小的特徵接起來 -> DoubleConv。"""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        # 用 bilinear 放大，不用 ConvTranspose，因為後者在小圖上容易出現棋盤格紋路
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        # concat 之後通道數 = 下面上來的 + skip 帶過來的
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)  # dim=1 是通道那一維
        return self.conv(x)


class ColorizationCNN(nn.Module):
    """Baseline：標準 4 層 U-Net。

    尺寸變化（C = base_channels = 32）：
        enc1 : 1  -> C    @ 32x32
        enc2 : C  -> 2C   @ 16x16
        enc3 : 2C -> 4C   @ 8x8
        bott : 4C -> 8C   @ 4x4    <- 最底層，幾乎看得到整張圖
        dec3 : 8C + 4C -> 4C @ 8x8
        dec2 : 4C + 2C -> 2C @ 16x16
        dec1 : 2C + C  -> C  @ 32x32
        head : C -> 2 (a, b)
    參數量大約 1.95M（use_global=True 再多 65,792）。

    use_global：實驗 1「全域語意」分支，在 bottleneck 加 GAP + FC。
        假設：模型沒學到整張圖的語意（這是天空？草地？），所以顏色猜不準。
        預設 False = 原本的 baseline。實驗 1 結果：val 25.185 vs 25.231，沒幫助，所以預設關掉
        （runs/global_fc 的權重要用 ColorizationCNN(use_global=True) 才載得進去）。
    """

    def __init__(self, base_channels: int = 32, use_global: bool = False):
        super().__init__()
        self.base_channels = base_channels
        self.use_global = use_global
        c = base_channels

        # ---- encoder：每往下一層，圖縮一半、通道變兩倍 ----
        self.enc1 = DoubleConv(1, c)
        self.enc2 = DoubleConv(c, c * 2)
        self.enc3 = DoubleConv(c * 2, c * 4)
        self.bottleneck = DoubleConv(c * 4, c * 8)
        self.pool = nn.MaxPool2d(2)  # 沒有參數，大家共用一個就好

        # ---- 全域分支：把 4x4 的 bottleneck 平均成「一個向量」代表整張圖 ----
        if use_global:
            self.gap = nn.AdaptiveAvgPool2d(1)      # (B, 8C, 4, 4) -> (B, 8C, 1, 1)
            self.global_fc = nn.Linear(c * 8, c * 8)  # 256 -> 256，學「整張圖是什麼」

        # ---- decoder：反過來，圖放大一倍、通道減半，順便把 encoder 的細節接回來 ----
        self.dec3 = Up(c * 8, c * 4, c * 4)
        self.dec2 = Up(c * 4, c * 2, c * 2)
        self.dec1 = Up(c * 2, c, c)

        # ---- 輸出：1x1 conv 把 C 個通道壓成 2 個 (a, b) ----
        # 不加 tanh：ab/110 大部分都在 ±0.6 內，用不到 tanh 的範圍限制，
        # 加了反而讓比較鮮豔的顏色更難學
        self.head = nn.Conv2d(c, 2, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, 32, 32)，已經除以 100 的 L
        e1 = self.enc1(x)                      # (B, C,  32, 32)
        e2 = self.enc2(self.pool(e1))          # (B, 2C, 16, 16)
        e3 = self.enc3(self.pool(e2))          # (B, 4C, 8, 8)
        b = self.bottleneck(self.pool(e3))     # (B, 8C, 4, 4)

        if self.use_global:
            g = self.gap(b).flatten(1)         # (B, 8C)：每個通道在整張圖的平均
            g = torch.relu(self.global_fc(g))  # (B, 8C)
            # 把全域向量「加」回 4x4 的每一格：每個位置都知道整張圖長怎樣
            # g[:, :, None, None] 把形狀變成 (B, 8C, 1, 1)，加的時候會自動複製成 4x4
            b = b + g[:, :, None, None]

        d3 = self.dec3(b, e3)                  # (B, 4C, 8, 8)
        d2 = self.dec2(d3, e2)                 # (B, 2C, 16, 16)
        d1 = self.dec1(d2, e1)                 # (B, C,  32, 32)

        return self.head(d1)                   # (B, 2, 32, 32)，已經除以 110 的 ab


if __name__ == "__main__":
    net = ColorizationCNN()
    n = sum(p.numel() for p in net.parameters() if p.requires_grad)
    y = net(torch.zeros(4, 1, 32, 32))
    print(f"Trainable parameters: {n:,}")
    print(f"Output shape: {tuple(y.shape)}  (expected (4, 2, 32, 32))")
    assert y.shape == (4, 2, 32, 32), "Output shape is wrong!"
