# AI 協作紀錄

**研究題目**　Learning Sparse Local Structural Constraints for Tiny Defect Detection  
**工作日期**　2026-12-05（台灣時間）  
**階段**　研究設計與探索性實作

| 工作 | 研究者提供／指定 | AI 實際貢獻 | 依據、失敗或修正 |
|---|---|---|---|
| 研究問題 | 正常資料、位置適應、稀疏 H、Null Space、灰階 CPU、真實瑕疵 | 擬定三個可反駁的 RQ、主對照與工程判準 | 將 Null Space 定義為規則的不可辨識集合，另列 affine centering 與容忍區。 |
| 文獻及資料審查 | DeepPCB、Nullspace PCA、Sparse PCA 和差分比較 | 查原論文、資料作者 repository、課程講義及公開課程頁。補入 cosparse analysis、Analysis K-SVD、位置式 PaDiM | DeepPCB 有人工補入的瑕疵、逐片模板與 bbox，改採單張／配對兩條路線。MVTec AD 承擔真實瑕疵的 mask 評估。 |
| 設計先行 | 先完成問題與實驗設計，再撰寫較多程式 | 先完成 LaTeX 設計稿，再建正常學習和評估程式 | 事先定義 tiny 面積、正常校準目標、主對照及 Grid／Cable 角色。採 3×3 patch、4×4 群組和 3 條規則，是 AI 提出的研究設計。 |
| 驗證與除錯 | 需要可重現與可測試 | 驗證 rank、Null Space、亮度 offset、配對零差、門檻、ROI、框配對與群組洩漏 | 初次 NumPy matmul 產生執行警告。改用等價 einsum 與逐元素乘積加總，重新以警告視為錯誤跑單元測試及 Grid。 |
| 探索實驗 | 初期只用 CPU，不大量合成瑕疵 | 沿用本專案的公開 MVTec AD Grid，執行灰階比較與消融 | Grid 已用於先前 pilot，且 tiny 樣本有限。保留 split、原始結果及負面讀法。 |
| 待研究者審核 | 課程要求交代研究、程式與 AI 分工 | 提供可複查的公式、程式、結果和討論 | 待本人確認課程平台格式、DeepPCB board group／bbox 規約、Cable 研究結果及論文 PDF。此紀錄未代填本人驗收。 |

## 發表時可解釋的判斷

1. 若固定差分在配對 PCB 上已抓到瑕疵，學習規則的價值須由同資訊比較量出來。
2. 正常影像校準的 5% 是影像級目標。固定門檻的實測誤報與區間仍要一起報告。

## 查驗紀錄

- [課程公開時程](https://in.ncu.edu.tw/~hhchen/courses/tarp/)。
- [DeepPCB 作者說明](https://github.com/tangsanli5201/DeepPCB)。
- 核心測試在 test_protocol.py。資料分割、規則、逐圖與逐區結果在 results_grid/。

## HW3 格式核對與反思

核對第 13 週講義後，採指定 arXiv preprint 樣式，把中文研究規格與英文論文正文分開，並從實驗 JSON 生成主表。前一輪只依第一講與公開行事曆判讀，漏了正文篇幅、指定範本、影片和 12/20 23:59:59 的繳交時間。

AI 加快了 baseline 實作、測試清單和表格整理。仍有兩個需要人工判斷的地方。首先，所有 tiny 結果為零且僅涉及四張影像，不能用退化的 bootstrap 區間證明方法等效。其次，三個消融變體選出同一組矩陣，沒有產生可歸因的模型差異。這兩點已寫入正文。研究者應自行重跑、查核及口頭解釋結果，並決定是否同意課程分享影片。
