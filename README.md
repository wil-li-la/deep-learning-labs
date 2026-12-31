# 深度學習課程的五個實作

從用 NumPy 手寫卷積網路，到壓縮 17 億參數的語言模型。每個實作都附訓練紀錄、對照實驗和已知限制。

> **English summary.** Five labs from an autumn 2026 graduate deep learning course: a CNN written in NumPy with hand-derived gradients, U-Net colorization, a small causal Transformer, semantic segmentation, and LLM quantization and pruning. Each folder has its own README (in Traditional Chinese) with results, controlled experiments and limits. The tasks, datasets and starter code came from the course, and Claude (an AI assistant) wrote a large part of the code in labs 2 to 5; each README says who did what. Datasets, weights and course-only files are not included, so training cannot be rerun from this repo alone. The tests and most charts run on a CPU without them.

![語意分割實驗的 19 組設定，驗證 mIoU 從 0.564 進步到 0.696，每組三個 seed，被退回的改動也列出來](04-segmentation/figures/miou_progress.png)

*第 4 個實作的實驗紀錄：一次改一件事，每組跑三次，沒有進步就退回。*

## 五個實作

| | 做了什麼 | 結果 | 比較的對象 |
|---|---|---|---|
| [1. 手寫 CNN](01-cnn-from-scratch/) | 用 NumPy 寫卷積、全連接、softmax 的前向和反向傳播，分類 20 種塗鴉 | 測試準確率 **82.3%** | 同架構的 PyTorch 版 90.0%；亂猜 5% |
| [2. 圖片上色](02-colorization/) | 用 U-Net 從灰階圖預測顏色 | 測試 PSNR **25.39 dB** | 直接輸出灰色 23.49 dB |
| [3. 故事結局](03-story-transformer/) | 525 萬參數的 Transformer，讀四句話後寫第五句 | 測試困惑度 **14.99** | 同一系列最初設定的驗證困惑度 26.79，最終模型是 15.29 |
| [4. 街景分割](04-segmentation/) | 把街景的每個像素分成 11 類 | 驗證 mIoU **0.696** | 課程 baseline 0.564（都是三個 seed 的平均） |
| [5. 壓縮語言模型](05-llm-compression/) | 量化和剪枝 Qwen3 | 1.7B 模型的線性層縮到 **25.5%**，困惑度 16.67 變 16.78 | 未壓縮的 fp16 |

名詞：
- **PSNR**：和正確答案的誤差換算成分貝，越高越好。
- **困惑度（PPL）**：模型預測下一個詞時平均在幾個選項之間猶豫，越低越好。
- **mIoU**：預測區域和正確區域的重疊比例，各類別平均，越高越好。
- **seed**：隨機種子。換 seed 重跑可以看出結果有多少是運氣。

## 哪些是我做的

- **課程提供**：題目、資料集、評分程式，以及起始碼（類別介面、資料載入、部分訓練迴圈和畫圖）。
- **第 1 個實作**：NumPy 各層和 PyTorch 模型的程式由我自己打。Claude 解釋梯度公式、檢查漏掉的項、教 PyTorch 語法。
- **第 2、3、5 個實作**：大部分程式由 Claude Code 寫。我決定要試什麼、看結果、選最終模型。
- **第 4 個實作**：程式由 Claude Code 寫，最後三輪實驗也是它依設定好的目標自動跑的。
- **這個公開版**：由 Claude 整理。清掉學號、路徑和資料集內容，補上測試、圖表程式和這些說明。模型的計算和實驗數字沒有改。

## 執行

需要 Python 3.11。測試在 CPU 上跑，不需要資料集和 GPU。

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests             # 48 個測試，約 10 秒（Apple M1 Pro）
python scripts/make_figures.py     # 從存下來的數字重畫圖表
python 04-segmentation/summarize_runs.py   # 重算分割實驗的平均和標準差
```

測試檢查的事：

- 手寫的梯度和數值微分、PyTorch 的結果一致。
- Transformer 看不到未來的詞，而且關掉遮罩時測試抓得到。
- 模型的參數量和 README 寫的一樣，表格數字可以從實驗紀錄重算。
- 量化、剪枝、GPTQ、AWQ 的函式在小矩陣上符合定義。

要重新訓練，需要課程的資料和幾個課程檔案。各 README 列出缺哪些、放在哪裡。

## 限制

- 這是課程作業，不是研究成果，也不是可以上線的程式。
- 第 1、2、3、5 個實作的每組設定只跑一次，小差距不能當結論。
- 第 2 到 4 個實作用同一份驗證集選模型和選設定，驗證分數會偏樂觀。第 5 個的設定是看測試集挑的，更要打折。
- 原本的作業 repo 是私人的，這裡沒有它們的 commit 歷史。

## 資料來源

[Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset)（Google，CC BY 4.0）、[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)（Krizhevsky, 2009）、[ROCStories](https://cs.rochester.edu/nlp/rocstories/)（Mostafazadeh et al., 2016）、[CamVid](http://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/)（Brostow et al., 2008）、WikiText-2、C4、[Qwen3](https://github.com/QwenLM/Qwen3)。

除了 Quick, Draw! 的幾張塗鴉，repo 裡沒有放任何資料集的內容，因為其他資料集沒有寫明可以轉載。
