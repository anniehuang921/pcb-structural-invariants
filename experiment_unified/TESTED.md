# Reviewer 檢查紀錄 · 2026-12-17

本次以既有實驗程式和封存數據整理 GitHub 入口。未改論文，未將這次核對描述為全量重新實驗。

| 實際執行 | 結果 |
|---|---|
| 原始 DeepPCB checkout，bash run.sh 後核對 audit/replay.sha256 | 1,500 對資料稽核，12 項測試通過，7/7 雜湊相符 |
| python3 verify_archive.py | 548 組逐圖彙總、驗證門檻、RC6 權重雜湊、跨表格點及 A3/A4 交集通過 |
| dense 的 preflight.py、guard.py、core.py、qa.py | 白名單、防洩漏煙霧測試、11×11 重新擬合、NMS、逆投影、SSIM 300 個位置及 O4/A2 封存逐圖比對通過 |
| rc6_run 的 audit.py、build_eval.py、train.py、verify.py | 重新擬合 1 個 Ridge 和 6 個 MLP，7 個 NPZ 的 SHA-256 均等於 results/train.csv。五張模板的小批次及直接投影測試通過 |
| rc7_fusion 的 adapt.py 和 compare.check() | 重新產生評估程式。確認 RC2/RC6 逐圖總數及 RC7 共用方法封存紀錄一致 |
| bash figures.sh、python3 plot_curves.py | 三例原圖重算與封存 NMS 相符，11×11 基底及 57,000 窗 AC 排序通過。重建 RC6 案例與 RC7 曲線，生成兩份核對用英文向量圖 |

以上使用已有 Python 3.12.16 環境及本機固定版本資料庫。在獨立副本中測試會寫入結果的步驟。未測全新環境下載、Linux 或 Windows，沒有從頭執行完整 replay_all.sh、全部 4,700 情境再校準、461 對所有模型重新推論、全量 bootstrap 或重新計時。封存曲線與區間來自既有實驗。未驗證期刊排版或逐像素圖檔一致性。

與舊封裝差異限交付和檢查。圖 3 使用三例精簡 NMS 陣列，S5 直接由權重計算，不再要求歷史快取。曲線另提供不依賴原始影像的核對圖。Git 不含私人報告、對話、原圖、完整快取或使用者的論文目錄。
