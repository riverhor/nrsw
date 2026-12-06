# NRSW 少量標註文件偽造偵測

[English](README.md) · [简体中文](README.zh-CN.md)

NRSW 以同一版型的真件估計每個欄位的正常變化，再從少量標記疑似竄改欄位的偽件找出偏離方向。最高欄位分數是頻譜峰值。原始照片在文件外保有足夠的背景資訊時，單獨使用的峰值分數 **T** 也會納入經真件校準的 JPEG 證據。**NRSW 分數 S** 也納入文件特徵與可用的欄位分類分數。論文分別檢驗在同一偵測器 R 中加入 T 或 S 之後，漏判率如何改變。

- [互動示範](site/index.html)。選取測試設定、偵測器與 ROC 誤報率，即可在同一批文件上比較 R、S、R + T 和 R + S 的 ROC 曲線、AUROC 與漏判率。同頁的 200 張範例證件可用來查看各欄位的證據、峰值來源與門檻判定。
- [研究結果](docs/results.md)。在六個資料集的 84 組偵測器與設定配對中，加入 S 後，5% 與 10% ROC 誤報率下的估計漏判率均下降。單獨加入峰值 T 時，兩個目標分別有 83/84 與 84/84 組下降。以 5% 目標比較 R + S 與較佳單一分數時，95% 同時信賴區間有 5 組支持組合、19 組支持單用，60 組含零。
- [研究重現](docs/reproduction.md)。從封存的校準與測試分數重算結果，或使用官方原圖和原切分重訓頻譜與對角峰值。[IDSpace 示範模型](examples/idspace/README.md) 使用獨立的展示切分。
- [訓練自己的版型](docs/training.md)。可使用原始影像或已擷取的特徵。在範例圖庫中可切換等權平均與最大值對照，各自使用真件校準的門檻。

在專案根目錄執行 `python research_results/verify.py` 可檢查數值。直接開啟 `site/index.html` 即可離線查看研究結果與範例。要親自驗證圖 1，可按「Inspect the card in Figure 1」，也可以依[本機推論指引](examples/idspace/README.md#score-a-gallery-image-locally)重新計算該張證件的峰值與 NRSW 分數。
