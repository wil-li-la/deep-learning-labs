# 2. 用 U-Net 幫灰階圖上色

輸入 32×32 的灰階圖，預測每個像素的顏色。最終模型在公開測試集的 PSNR 是 **25.39 dB**，什麼都不做、直接輸出灰色是 23.49 dB。

![U-Net 架構：三層編碼器、一個瓶頸層、三層解碼器，用跳接連起來，共 1,947,746 個參數](figures/unet.jpg)

圖片先轉成 Lab 色彩空間：L 是亮度，a 和 b 是顏色。模型看 L，預測 a 和 b。

- 資料：CIFAR-10 裡顏色夠明顯的圖。訓練 40,000 張、驗證 4,000 張、公開測試 1,000 張。
- **PSNR**：把誤差換算成分貝，越高越好。

## 誰做了什麼

- **課程提供**：資料切分、評分程式 `evaluation.py`、notebook 的資料載入和存檔骨架。
- **Claude 寫的**：依我的要求寫出 U-Net、分析腳本和表格程式，也畫了架構圖。
- **我做的**：決定要試哪些改動、提出假設、看結果、選最終設定。
- 例外：`runs/cosine` 是 Claude 自己加跑的，不是我要求的，所以沒畫進下面的圖。

## 結果

![十一組設定的驗證和測試 PSNR，每組只跑一次](figures/ablation.png)

- **有幫助的是 EMA**（用訓練過程中權重的移動平均來評分）：驗證 +0.17 dB。不用 EMA 時，同一個模型每個 epoch 的驗證分數會跳約 0.2 dB。
- **換損失函式、加全域特徵、加 weight decay 都沒有明顯幫助。** 差距在 0.05 dB 以內就當作分不出來，L2 損失則是變差。
- **隨機裁切再加 0.07 dB**，只跑一次，證據不強。訓練從 30 拉到 50 個 epoch 只多 0.01 dB，等於沒有差別。

完整數字在 [`runs/ablation.md`](runs/ablation.md)，最終模型每個 epoch 的紀錄在 [`runs/final/output_log.txt`](runs/final/output_log.txt)。

## 顏色還是偏淡

最終模型的平均彩度是 9.55，真實圖片是 15.30。同一個灰色物體可能是紅的也可能是藍的，誤差型的損失函式會鼓勵模型猜中間的顏色。PSNR 也獎勵這種保守答案，所以分數高不代表看起來鮮豔。這次沒有請人評分，也沒有用感知指標。

## 除錯紀錄：Mac 上訓練出 NaN

在 Apple GPU（MPS）上，第一層權重有時一開始就變成 NaN。原因是搬資料時用了 `non_blocking=True`：資料還沒搬完，那塊記憶體就被下一批資料蓋掉，模型吃到壞掉的數字。開啟時兩次都壞，關閉時兩次都正常。所以程式現在只在 CUDA 上開這個選項。

## 執行

```bash
python -m pytest tests/test_02_colorization.py   # 在 repo 最上層執行，不需要資料
python 02-colorization/runs/make_table.py        # 重新產生 ablation.md
```

重新訓練需要課程提供、這裡沒有放的檔案：`evaluation.py` 和 `dataset/{train_lab,val_lab,test_public}.npy`。放好後打開 `train.ipynb`。`analysis/` 的腳本還需要訓練好的權重，權重沒有保留。最終訓練在 Apple M1 Pro 上花 1,958 秒。

## 限制

- 每組設定只跑一次，而且用驗證集挑最好的 epoch。
- **原本的專案資料夾已經遺失，** 這份是從 Claude Code 的對話紀錄救回來的。結果的數字和訓練紀錄還在，notebook 的輸出圖和權重不在了。`make_table.py` 和 `analysis/` 是依紀錄重建的，`analysis/` 重建後沒有重新執行。
- 這裡沒有放上色前後的對照圖，因為 CIFAR-10 沒有寫明可以轉載圖片。

參考：Ronneberger et al., *U-Net* (2015)。資料：Krizhevsky, *Learning Multiple Layers of Features from Tiny Images* (2009)。
