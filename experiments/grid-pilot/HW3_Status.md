# HW3 講義核對與實驗進度

## 課程要求

依第 13 週 HW3 講義，**12/20 23:59:59** 前繳交。這是本專題採用的日期。公開課程網站另列 12/21 為期末活動日期。

| 講義要求 | 目前狀態 |
|---|---|
| LaTeX 單欄、指定 arXiv preprint style，正文 3–10 頁 | 英文正文已換成指定範本。中文完整研究計畫另見 Research_Protocol.tex。 |
| 論文 LaTeX 原始碼、編譯後 PDF | 原始碼、arxiv.sty、結果表來源已齊。已由 LaTeX 編譯為 3 頁 PDF，確認單欄、表格、公式與參考文獻。 |
| 一個資料庫，附 README、程式、設定、種子與重現指令 | 本機專案已整理。主表可以由實驗輸出重新生成。課程用 repository 尚未建立。 |
| 論文短版 AI 聲明、另繳 AI 使用反思 | 正文附 AI usage statement，另附協作與反思紀錄。 |
| 5 分鐘 YouTube 影片，3 分鐘研究與發現、2 分鐘 AI 使用 | 待錄製。提交時需聲明是否同意課程分享，尚未代填。 |

- [第 13 週 HW3 講義](https://docs.google.com/presentation/d/1m3a8iEf62755z7ZaZgd4Pux5FB1vU0E1IYZVxU6xrVs/edit)
- [課程指定 Overleaf 範本](https://www.overleaf.com/latex/templates/style-and-template-for-preprints-arxiv-bio-arxiv/fxsnsrzpnvwc)

## 實驗從資料到結果

| 環節 | 實際設置 | 已有成果 |
|---|---|---|
| 資料切分 | MVTec AD Grid，1024×1024 灰階。正常訓練圖 264 張固定切 158 fit、53 validation、53 calibration。測試為 21 正常、57 瑕疵。種子 20261205。 | split.json 記錄角色與解碼影像雜湊。官方測試影像未參與擬合或門檻估計。 |
| 正常訓練 | 3×3 patch、4×4 位置分組。每張 fit 圖每組抽最多 128 patches。從 414 條兩點或四點規則，逐條選 3 條正常變異低的線性檢查。 | 16 組矩陣全部 rank 3，Null Space 各 6 維。48 條規則都用了 4 個像素。每組合計覆蓋 9 個 offset 中的 8 個。 |
| 正常校準 | 單圖取最大分數。各方法以 53 張正常 calibration 的第 52 小值當門檻，嚴格大於才叫警報。 | Sparse 門檻 9.0095，dense 9.6694。兩法用同一個 5% 校準目標，各自的原始分數尺度與門檻有差異。 |
| 真實瑕疵測試 | 原始 mask 做 8-connected component。面積 ≤256 pixels 的區域定義為 tiny，區域至少 10% 像素過門檻才算命中。 | 170 個總區域中，6 個 tiny 分布於 4 張圖。10 個方法都為 0/6。6 個區域內甚至沒有像素越過各自門檻。 |
| 消融 | 全域／位置式、兩點／最多四點、取消中心敏感度、取消 coverage、兩者皆取消。 | 移除中心或 coverage 條件仍選出與主方法完全相同的矩陣，這組資料無法識別條件的邊際效果。兩點版的正常誤報降至 2/21，tiny 仍為 0/6。 |
| 正常影像診斷 | 正常 validation 加亮 5/255，以及水平、垂直各正負 1 px，於共同有效區域計分。 | Sparse 在 53 張原始圖與每個擾動條件下都各報 3 張。這是計數，未證明所有警報出現在同一批影像。 |
| 後續確認 | Cable 用相同正常校準與真實 mask 的實驗規格。DeepPCB 另外使用有模板／無模板的資訊對等比較。 | Cable 與 DeepPCB 無實測結果。DeepPCB runner 已通過核心單元測試，板件分組與 bbox 端點仍須在真實資料上確認。 |

## 主結果

| 方法 | Tiny 命中 | 正常誤報 | Pixel AP | CPU 每張中位數 |
|---|---:|---:|---:|---:|
| 位置群組化 Sparse | 0/6 | 5/21 | 0.92% | 17.53 ms |
| Dense minor PCA | 0/6 | 3/21 | 0.86% | 33.32 ms |
| 固定差分 | 0/6 | 2/21 | 0.93% | 10.07 ms |
| 正常 Median | 0/6 | 0/21 | 1.02% | 0.24 ms |
| 兩點 Sparse | 0/6 | 2/21 | 0.93% | 10.08 ms |

Grid 確實已完成 CPU 實測，結果未支持稀疏條件改善 tiny 定位。策略上的主要限制是 tiny 只來自四張影像，加上主方法的正常誤報高達 5/21。整組 5% 是校準目標，實測值要另讀。正式期末稿可把這輪當成可重現的負結果，避免將 Cable 或 DeepPCB 方案當成已驗證的成果。
