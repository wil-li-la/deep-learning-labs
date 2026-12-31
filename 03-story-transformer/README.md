# 3. 用小型 Transformer 寫故事的最後一句

讀四句話的小故事，預測第五句。從零訓練，525 萬參數，在公開測試集（4,907 則故事）的困惑度是 **14.99**。

![模型架構：詞向量加位置，四層因果自注意力和前饋網路，輸出和詞向量共用權重](figures/architecture.jpg)

- **困惑度（PPL）**：模型每猜一個詞，平均在幾個選項之間猶豫。越低越好，只計算第五句。
- **因果遮罩（causal mask）**：讓模型只能看前面的詞。沒有它，模型會直接偷看答案。
- 資料：ROCStories，五句話的英文短故事。訓練 88,335 則、驗證 4,908 則。

## 誰做了什麼

- **課程提供**：資料、tokenizer（把文字切成詞的工具）、各層的類別介面、評估和生成函式。
- **Claude Code 寫的**：模型各層的計算、測試、實驗腳本和資料分析。
- **我做的**：決定實驗方向、檢查結果。共用權重是我看到預測排名異常後決定試的，結局 adapter 是我的想法。

## 結果

![三種模型乘三種訓練方式的驗證困惑度，改成對全部句子算 loss 的那組最低](figures/ablation.png)

- **影響最大的是訓練目標。** 只用第五句算 loss 時，困惑度約 24 到 27。改成對整個故事的每個詞都算，降到約 17。每則故事能學的詞從約 13 個變成約 65 個。
- **共用權重**（輸入和輸出用同一張詞向量表）少了 205 萬個參數，三種訓練方式下都更好。
- **結局 adapter**（只在第五句啟用的小模組）沒有穩定的幫助，差距在 0.5 以內，有好有壞。最終模型沒有用它。
- 最後把學習率從 0.0003 調到 0.002，訓練 30 個 epoch，驗證困惑度 15.29，測試 14.99。訓練花 500 秒（RTX 5080）。

圖中的三種訓練方式是一個疊一個加上去的，所以不能單獨解讀 warmup 和 cosine 在最後一組的貢獻。完整表格用 `experiments/summarize.py` 產生。

## 拿掉因果遮罩會怎樣

| | 驗證困惑度 | 生成的結局 |
|---|---|---|
| 有遮罩 | 26.79 | He was able to finish the class. |
| 沒有遮罩 | 1.0014 | DanDanDanDan thr thrDanDanDanHe 2 hours. |

沒有遮罩時分數近乎完美，但模型只學會抄下一個詞。真正生成時沒有答案可抄，就輸出亂碼。**分數好到不合理時，先查有沒有洩漏。** 測試會改掉後面的詞，確認前面的輸出不變，也會確認關掉遮罩時抓得到洩漏。

## 模型真的有讀故事嗎

- 把前四句換成別的故事，困惑度變成約 3.7 倍，所以它有用到前文。
- 但結局常常很籠統。例如一則講學生被留校的故事，模型寫「Dan was happy he had gotten detention.」，文法對，意思不通。
- 共用權重帶來的進步，約 75% 來自前文已經出現過的詞。前文沒出現過的詞反而略差（69.9 到 71.1）。

## 執行

```bash
python -m pytest tests/test_03_story_transformer.py      # 在 repo 最上層執行，不需要資料
python 03-story-transformer/experiments/summarize.py     # 印出全部實驗的表格
python 03-story-transformer/experiments/plot_runs.py     # 畫每次實驗的訓練曲線
```

重新訓練需要課程提供的 `dataset/{train,val,test_public}.jsonl` 和 `model/tokenizer.json`，以及 `tokenizers` 套件。放好後打開 `train.ipynb`。

## 限制

- 每組只跑一次，0.2 以內的差距不當作有意義。
- 沒有和 n-gram 或現成的小型語言模型比較，所以 14.99 只能和這裡的其他設定比，不能說在外界算好或不好。
- `run.json` 裡的故事原文、故事編號和生成範例都刪掉了，因為 ROCStories 要申請才能取得。

參考：Vaswani et al., *Attention Is All You Need* (2017)；Press & Wolf, *Using the Output Embedding to Improve Language Models* (2017)；Houlsby et al., *Parameter-Efficient Transfer Learning for NLP* (2019)。資料：Mostafazadeh et al., *A Corpus and Cloze Evaluation for Deeper Understanding of Commonsense Stories* (2016)。
