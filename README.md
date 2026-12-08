# PCB 局部結構量與瑕疵定位

Mini-Thesis 探討同版型 PCB 的正常模板與待測影像經對位後，哪些局部量測能容忍正常位移，同時保留瑕疵訊號。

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

## 如何核對數字

尺度實驗使用 74 對影像、464 個標註框。每張最多取五個位置時，13×13 直接差分命中 333 個框，其中斷線 65/106。逐框表中選取 `class_id=1`，加總 `local_rms13` 即可核對斷線結果。固定候選名額和驗證集鎖定門檻是兩種評估條件，各表需依相應條件解讀。

原始影像依各輪說明從 [DeepPCB 官方儲存庫](https://github.com/tangsanli5201/DeepPCB) 取得。各輪保留當時的假設、限制與結果，最新進度以本頁為入口。
