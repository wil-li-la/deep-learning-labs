# 1. 用 NumPy 手寫 CNN

不用深度學習框架，自己寫卷積網路的前向和反向傳播，分類 Google Quick, Draw! 的 20 種塗鴉。測試準確率 **82.3%**，同架構的 PyTorch 版是 90.0%。

![NumPy 版和 PyTorch 版五個 epoch 的驗證準確率，最後是 80.2% 和 88.3%](figures/val_accuracy.png)

## 模型

```mermaid
flowchart LR
  A["28×28 塗鴉"] --> B["卷積 1→8<br/>3×3 + ReLU"] --> C["卷積 8→16<br/>3×3 + ReLU"] --> D["攤平 12,544"] --> E["全連接<br/>512 → 128"] --> F["softmax<br/>20 類"]
```

- 資料：完整資料集有 345 類，課程取 20 類。訓練 100,000 張、驗證 20,000 張、公開測試 1,000 張。
- 訓練：batch 128、5 個 epoch、學習率 0.001、seed 0，在 CPU 上跑。

## 誰做了什麼

- **課程起始碼**：`_Layer` 介面、資料載入、訓練迴圈、畫圖。
- **我寫的**：`model/layer.py` 裡 Conv2D、Linear、ReLU、Softmax 的前向和反向，`model/network.py` 的網路，超參數，以及 PyTorch 版的模型、損失函式和最佳化器。
- **Claude 幫忙**：解釋卷積和 softmax 的梯度、檢查漏掉的項、教 PyTorch 語法、給除錯順序。

## 結果

| | 最佳化器 | 驗證準確率 | 測試準確率 | 一個 batch 的時間 |
|---|---|---|---|---|
| NumPy | SGD | 80.2% | **82.3%** | 約 1.8 秒 |
| PyTorch | Adam | 88.3% | **90.0%** | 約 0.041 秒 |

- **準確率的差距不能只算在最佳化器頭上。** 兩邊的權重初始化也不同。要分清楚得補「NumPy + Adam」和「PyTorch + 相同初始化 + SGD」，這兩組沒有跑。
- **NumPy 版慢約 40 倍**，因為卷積用 Python 迴圈逐格計算。一個 epoch 約 23 分鐘。這樣寫是為了看清楚每一步，沒有做向量化。
- PyTorch 版第 3 個 epoch 之後驗證 loss 開始上升（0.390 到 0.460），已經過擬合。

## 除錯紀錄：loss 完全不動

一開始不管學習率設 0.0005 還是 0.5，loss 都停在 2.9957，也就是 ln 20，等於亂猜。

1. **先懷疑反向傳播。** 用數值微分比對（把權重加減一點點，看 loss 變多少），結果一致，所以梯度沒錯。
2. **再看每一層輸出的標準差。** 從第一層的 0.02 一路縮到最後的 0.000014，訊號在網路裡消失了。
3. **原因是初始化。** 權重固定乘 0.01，層數一多就越乘越小。改成 He 初始化（依輸入數量決定大小）後，最後一層的標準差回到約 1.1，loss 開始下降。

`tests/test_01_cnn_from_scratch.py` 可以重現第 1 步和第 3 步。

## 執行

```bash
python -m pytest tests/test_01_cnn_from_scratch.py   # 在 repo 最上層執行，不需要資料
```

重新訓練要先準備資料，再打開 `numpy_cnn.ipynb` 或 `pytorch_cnn.ipynb`（另外需要 `tqdm` 和 Jupyter）：

- `data/train_val/<類別>.npy`：每類 6,000 張，前 5,000 張訓練、後 1,000 張驗證。課程的檔案不公開，可以從 [Quick, Draw! 的 NumPy 版](https://github.com/googlecreativelab/quickdraw-dataset#preprocessed-dataset)自己取 6,000 張，但抽到的圖不同，數字會有出入。檔名的空白改成底線，類別名稱在 notebook 裡。
- `data/test_public.npz`：課程切好的測試集，不公開。沒有它就跑不了測試那幾格。

notebook 保留了原本的輸出。

## 限制

- 每個版本只跑一次。
- 測試集只有 1,000 張，95% 誤差範圍大約是正負 2 個百分點。
- 計時是在同一台電腦上讀進度條得到的，不是嚴謹的效能測試。

塗鴉來自 The Quick, Draw! Dataset，Google，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
