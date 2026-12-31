| 實驗 | 改了什麼 | val PSNR (dB) | vs baseline | val chroma | test PSNR (dB) | best epoch |
|---|---|---|---|---|---|---|
| grey | ab = 0（全灰） | 23.67 | | 0.00 | 23.49 | |
| baseline | baseline（U-Net, Adam 1e-3, L1, 沒 scheduler, bs 128, 30 epoch, hflip） | 25.231 |  | 7.62 | 25.105 | 16 |
| adamw_wd0.05 | Adam → AdamW(weight_decay=0.05) | 25.266 | +0.035 | 8.09 | 25.128 | 16 |
| aug_bright | + EMA + 亮度 augmentation（L 整張 ±0.1，也就是 ±10 L 單位） | 25.427 | +0.196 | 8.78 | 25.301 | 24 |
| aug_contrast | + EMA + 對比 augmentation（L 對整張平均拉伸 ×0.8~1.2） | 25.403 | +0.172 | 8.69 | 25.338 | 23 |
| aug_crop | + EMA + random crop（四邊 reflect pad 4，再隨機切回 32x32） | 25.472 | +0.241 | 9.16 | 25.361 | 30 |
| cosine | + CosineAnnealingLR(T_max=30)（不是使用者要求的，是 Claude 自己跑的） | 25.241 | +0.010 | 9.02 | 25.133 | 22 |
| crop_50ep | + EMA + random crop，30 → 50 epoch | 25.482 | +0.251 | 9.41 | 25.390 | 37 |
| ema | + EMA 權重（decay 0.999，val / 存檔都用 EMA 的權重） | 25.398 | +0.167 | 8.74 | 25.267 | 22 |
| final | 最終模型：baseline + EMA + random crop，50 epoch | 25.482 | +0.251 | 9.41 | 25.390 | 37 |
| global_fc | + bottleneck 加 GAP + FC(256→256) + ReLU，加回特徵（use_global=True） | 25.185 | -0.046 | 8.26 | 24.945 | 27 |
| l2_logmse | L1 → 每張圖 L2 + 0.007·ln(MSE+1e-4)，ab 空間 | 25.203 | -0.028 | 9.13 | 25.088 | 17 |
| l2_loss | L1 → L2 (nn.MSELoss) | 25.084 | -0.147 | 9.38 | 24.989 | 26 |
| logmse_loss | L1 → 每張圖 log MSE（10*log10(MSE+1e-4)，ab 空間） | 25.259 | +0.028 | 7.93 | 25.054 | 23 |

每個 epoch 之間的 val 大約會跳 ±0.2 dB，而且每個實驗都只跑一次，差距小於 0.05 dB 不能算數。
