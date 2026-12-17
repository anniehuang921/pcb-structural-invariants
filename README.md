# HW3 · CPU-only PCB defect localization

研究問題是，在固定誤報預算下，如何把局部的正常預測誤差轉成能落在 PCB 瑕疵框內的警報？本版以正常模板擬合，涵蓋 **RC2 密集重建、RC6 遮住中心的預測、RC7 多尺度融合**。早期 H、有限體與固定前五候選實驗另列於下方。

| 目的 | 入口 |
|---|---|
| 從零安裝、固定 DeepPCB 版本、自訂切分、種子和完整重跑 | [實驗指南](experiment_unified/README.md) |
| 逐項追溯主文與補充表圖、製圖指令 | [表圖對照](experiment_unified/TRACE.md) |
| 查原始歷史數值 | [三種門檻與 Top-K](experiment_unified/rc7_fusion/results/comparison.csv) · [預算與命中框數](experiment_unified/rc7_fusion/results/budgets.csv) · [RC6 逐種子](experiment_unified/rc6_run/results/all.csv) |
| 審查驗證範圍及未測事項 | [驗證紀錄](experiment_unified/TESTED.md) |

在 repo 根目錄執行下列命令即可核對封存數字。只需 Python 3.12 標準庫，不需要 GPU、原始影像或訓練。

```sh
python3 experiment_unified/verify_archive.py
```

**如何讀結果**　歷史評估共 234 對、1,467 框。在回顧式 0.5 FP/Image 預算下，三尺度平均的 Pixel-wise 命中 696 框，Window RMS 命中 360 框。單尺度 13×13 在相同曲線預算命中 724 框，但套用驗證集真框鎖定門檻只命中 396 框、39 次誤報。這兩種數字回答不同問題。CPU 實測不能用來推論耗電，完整 Saab 換基也沒有提升相同條件下的線性 Ridge。

本版不附 DeepPCB 原圖、個人工作紀錄或論文。自訂來源群切分不同於官方排行榜，重複探索過的歷史資料不能支持外部泛化主張。下列早期研究的分母及配準規則各異，不可與主表合併。

## 早期實驗存檔

早期 Mini-Thesis 探討同版型 PCB 的正常模板與待測影像經對位後，哪些局部量測能容忍正常位移，同時保留瑕疵訊號。

| 進度 | 內容與入口 |
|---|---|
| 已完成 | [六種檢查器：模板線寬、線間淨距與差分基準](experiments/six-checks/README.md)。每圖前五：11×11 扣梯度 74/164、直接差分 69/164。 |
| 已完成 | [多重結構約束與共同觸發](experiments/multi-structure/README.md) · [中文圖解](experiments/multi-structure/Structural_Checks.pdf)。固定 24 對上，連續性 47/164、三規則聯集 59/164、同格至少兩票 1/164。 |
| 已完成 | [有限體交集 POC](experiments/finite-field/README.md) · [中文圖解](experiments/finite-field/Finite_Field_POC.pdf) · [英文草稿](experiments/finite-field/manuscript.md)。理想單像素唯一解碼，DeepPCB 主尺度 0/164，另附對位與失敗稽核。 |
| 已完成 | [DeepPCB 第一輪](experiments/deeppcb-first/README.md)：正常模板位移、局部矩陣與驗證門檻。[實驗報告](experiments/deeppcb-first/DeepPCB_H_Report_v2.pdf) |
| 已完成 | [第二輪實驗報告](experiments/deeppcb-recheck/DeepPCB_Experiment_Report.md)：對位、差分、梯度投影與正常子空間。[重現指令](experiments/deeppcb-recheck/README.md) |
| 已完成，探索分析 | [視窗尺度及命中重疊](experiments/deeppcb-recheck/DeepPCB_Scale_and_H_Review.md)；[逐框數據](experiments/deeppcb-recheck/scale_results/label_matches.csv) 與 [重現指令](experiments/deeppcb-recheck/Reproduce_Scale.md) |
| 設計階段 | [一週實驗設計](experiments/deeppcb-recheck/DeepPCB_OneWeek_Design.md)。後續討論擴及幾何、連通和多個局部量測的空間交集。其檢測效果尚待驗證。 |
| 早期探索 | [Grid 單張影像實驗與當時的課程稿](experiments/grid-pilot/README.md)。Grid 與 DeepPCB 分開評估。 |

### 如何核對早期數字

尺度實驗使用 74 對影像、464 個標註框。每張最多取五個位置時，13×13 直接差分命中 333 個框，其中斷線 65/106。逐框表中選取 `class_id=1`，加總 `local_rms13` 即可核對斷線結果。固定候選名額和驗證集鎖定門檻是兩種評估條件，各表需依相應條件解讀。

原始影像依各輪說明從 [DeepPCB 官方儲存庫](https://github.com/tangsanli5201/DeepPCB) 取得。各輪保留當時的假設、限制與結果，最新進度以本頁為入口。
