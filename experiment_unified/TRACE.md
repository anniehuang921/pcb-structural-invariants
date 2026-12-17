# HW3 表圖追溯

編號依作者指定。所有路徑從 experiment_unified 起算。這是數值來源索引，沒有修改論文。先讀 [重現指南](README.md)。[plot_curves.py](plot_curves.py) 產生供核對資料的英文曲線，版面可能與排版稿不同。

## 主文

| 項目 | 檔案、篩選與交叉檢查 |
|---|---|
| 表 1 · 切分 | [manifest](protocol/manifest.csv) 按 role、group 計唯一 id，框數合計 class1 到 class6。對照 [summary](audit/summary.json) 的 roles、groups 及 [ID 清單](split_manifest.json)。fit 的 6,697 框僅供稽核，不作模型標籤。 |
| 表 2 · 配置 | [dense/core.py](dense/core.py) 的 blocks、fit、back、nms，加上 [stage1](dense/stage1.py)、[stage2](dense/stage2.py)、[中央訓練](rc6_run/train.py)、[中央推論](rc6_run/predict.py)、[fusion](rc7_fusion/fusion.py)。整窗中心從 6 至 633 以指定步長採樣，中央預測用步長 1。警報位置統一在 [12,628)²。 |
| 表 3 · Context | [正常中心 MSE](rc6_run/results/clean.csv) 按 a、b0–2、c0–2 分組算術平均。定位用 [overview](rc6_run/results/overview.csv) 的 curve，逐種子見 [all](rc6_run/results/all.csv)。Ridge 202 框，像素 MLP 平均 75.67 框，Saab MLP 平均 63 框。MSE 來自正常模板，與歷史框召回分開讀。置信區間見 [bootstrap](rc6_run/results/bootstrap.csv)，b 對 a、c 對 b。 |
| 表 4 · 採樣 | [o](dense/results/o/test/metrics.csv) 的 O11/5/4/2/1 對應步長 11/5/4/2/1，curve 命中 282/718/696/727/705。取樣消融另查 [s1](dense/results/s1/test/metrics.csv) 的 A2_grid、A2（81、696）。[overlap.py](dense/overlap.py) 的 RMS 是 11×11 同像素跨窗 RMS（675），不要和 A4 混用。 |
| 表 4 · 聚合與尺度 | [s2](dense/results/s2/test/metrics.csv) 篩 curve。A4 整窗 RMS 廣播再平均，A3 先逐像素平均帶符號殘差再取絕對值。各自除正常 P95 後等權平均。360 與 696 的差異同時包含平滑與順序。S7、S11、S13 分別 609、696、724。RC7 [f](rc7_fusion/results/f/test/metrics.csv) 重算三尺度及 A3。 |
| 表 5 · 固定門檻 | [comparison](rc7_fusion/results/comparison.csv) 分列 normal、valGT。在各方法 test/metrics.csv 讀 threshold。valGT 對照同層上一級 lock.json 及 validation/metrics.csv 的 curve。S13 的 valGT 命中 396，FP 39。normal 命中 694，FP 114。回顧曲線的 724 不屬於這兩種門檻。 |
| 圖 3 · 定位 | [build.py](hw3_pcb_figures/build.py) → hw3_pcb_figures/aggregation.pdf 和 PNG。[samples.csv](hw3_pcb_figures/samples.csv) 含框序、裁切、原分數和警報。依 dense/results/s2/test/gt.csv 的 (id,box) 比對 curve。各方法原門檻 A4 1.3895438987131417、A3 3.512670439954654。重算全圖，對照 points/ 中三例封存的 NMS 排名、分數與 RC7 A3，繪圖才裁切並以門檻為色階單位。 |
| 圖 4 · 融合 | [curves](rc7_fusion/results/curves.csv) 選 S13、S11、A3、Max、Med、Min、Joint。plot_curves.py → Fig4.pdf。[chart.py](rc7_fusion/chart.py) → rc7_fusion/RC7_FROC.png，原 RC7 六線版本不含 S11。比較 2 FP/Image 時 Med 1,122 相對 S11 944 為 +12.13 個百分點，相對 S13 1,004 為 +8.04。 |

圖 3 三列按 Pixel-wise 獨中、皆中、RMS 獨中分層，限最長邊 ≤64、96×96 居中有效裁切、無其他框相交。最接近各層合格框中位面積者優先，再按 ID、框序打破平手，不重用影像。12100051、12100023、12100060 均屬 group12100，不能估計頻率。全體分別有 393、303、57 框，另有 714 框皆漏。

## 補充資料

| 項目 | 檔案、篩選與交叉檢查 |
|---|---|
| 表 S1 · 配置 | [RC2 設計](dense/DESIGN_RC2.md)、[RC7 設計](rc7_fusion/DESIGN.md) 配合上述表 2 程式。A0 絕對差，A0m 3×3 中值，A1/A2 像素與 Saab Ridge，A3/A4 空間與能量，A5 7×7 的 1−SSIM，A6a/b/c 中央預測。尺度分母在 dense/results/p95_{7,11,13}.json，依序為空間與 RMS。 |
| 表 S2 · CPU | [RC2](dense/results/cpu.csv)、[RC6](rc6_run/results/cpu.csv)、[RC7](rc7_fusion/results/cpu.csv)。對應 dense/bench.py、rc6_run/bench6.py、rc7_fusion/compare.py 的 bench。5 張暖機後各歷史群前 8 張，共 24 張，含解碼與 NMS。P50/P95 單位 ms，程序峰值 MiB。A3 兩輪均有測量，引用需標版本。 |
| 表 S3 · 預算 | [budgets](rc7_fusion/results/budgets.csv) 的 fp0.1 至 fp5.0 為命中數，除以 1,467 才是召回率。0.5 的區間查 [bootstrap](rc7_fusion/results/bootstrap.csv)，1/2/5 查 rc7_fusion/results/ci_{1,2,5}.csv。選 a、b、op=curve、unit=image 或 group，low/high 乘 100 為百分點。 |
| 圖 S3 · Saab | 同圖 3 腳本 → hw3_pcb_figures/saab.pdf 和 PNG。使用 dense/models/saab11.npz，以 [equivalence](dense/results/equivalence.csv) 的 n=57000 檢查基底雜湊。依 corruption.csv 取乾淨訓練窗，檢查 [AC 變異排序](hw3_pcb_figures/ac.csv)。12100051 模板和待測的 DC、AC1–3 為去偏置響應，展示步長 1，同通道共享色階。非濾波器權重、非警報分數。 |
| 圖 S4 · 曲線 | [RC6 逐種子曲線](rc6_run/results/froc.csv) 與 [跨版本曲線](rc7_fusion/results/curves.csv)。後者 A2、A6a/b/c 由 plot_curves.py 畫成 FigS4.pdf，b/c 按三種子平均。原始繪圖 rc6_run/figures.py 的 froc() 需完整重跑產出的 A2_curve.npz。兩圖均按 0.01 預算格點繪線，查表不從線段內插。 |
| 圖 S5 · 案例 | [alarms](rc6_run/results/alarms.csv) 和 [diagnostics](rc6_run/results/diagnostics.csv) 篩 model=b0、op=curve，種子 20261217。各取第一筆命中、未配對、below、suppressed。rc6_run/figures.py 的 examples() 從封存權重重算分數，核對警報座標上的值，輸出 rc6_run/results/Cases.png。 |

## 逐案核對

每版 results 下的 s1、s2、o、a、b0–2、c0–2、f 各有 validation 和 test。metrics.csv 以 method、op 定位。cases.csv 每圖 matches 是零起算的框序與警報序，gt.csv 的 rank 則從 1 起算。未配對數除影像數會得到 FP/Image。歷史測試曲線可用 117 次 FP，驗證可用 113 次。分數同分整批納入，部分方法用不完預算。不同方法的門檻數值不能互換。完整重算依 [assess.py](dense/assess.py) 和 [evaluate.py](src/evaluate.py)。
