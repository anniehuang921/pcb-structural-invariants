# 多尺度正常恢復殘差在 PCB 瑕疵定位中的尺度互補與校準限制

本目錄是 nuisance-calibrated-saab 分支的獨立實驗。先讀 Nuisance_Saab_Report.pdf，或用 results/metrics.csv 查任一方法的結果。Protocol.md 是計算前提交的方案，資料及模擬使用種子 20261209，重抽種子 151。歷史集 74 對已被多次檢視。

## 重現

從本研究分支或重現包根目錄開始。Python 3.12.16，NumPy 2.3.5，Pillow 13.0.0，ReportLab 4.4.9，另需 pypdf。已驗證平台為 Apple M6 / macOS，時間均以 CPU 秒計。PDF 需設定可嵌入的繁體中文字型。
```bash
git clone https://github.com/tangsanli5201/DeepPCB.git /tmp/DeepPCB
git -C /tmp/DeepPCB checkout 08e98c4db5922613fb97176eb3d6497d48260cb1
export DEEPPCB=/tmp/DeepPCB
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd experiments/nuisance_saab
python run.py
python evaluate.py
python diagnostics.py
python evidence.py
python report.py
```

資料依原始 sample.json 固定。官方影像從 $DEEPPCB 讀取。原始模型、合成陣列、標註、對位程式、全圖掃描器、配框規則都以舊版本為依據。從原始資料重新產生合成陣列的設定可見 saab_tiny_defect/data.py 和 config.json。本分支重訓 Ridge，比對原始模型，編譯成像素上的仿射矩陣以節省推論成本。已重新比對驗證、歷史圖每張 3,136 格中 B1/B2 的分數和峰點。正常模板提供訓練、模擬與對位參考；恢復器預測乾淨的測試 patch，沒有直接把兩張圖相減。既有資料包不含獨立的實體正常重拍。新增結果不能驗證外部泛化。

## 數學與操作定義

* 完整 Saab 將 DC 與正交補空間內的 PCA 方向組成 U。偏置包含中心化與 AC 平移。資料擾動、取整與裁切均在變換前處理。Ridge 以平均平方損失、λ=4、未懲罰截距估計。正交變換保存歐氏距離與 Frobenius 懲罰，故像素及完整 Saab 的重建一致。
* 對每個正常擾動驗證 patch 計算 r=z−預測正常特徵；以這批 r 估計中心 m 與算子 T。對角型使用樣本標準差下限 1。協方差型為 [0.9Σ+0.1 tr(Σ)I/d+I] 的對稱逆平方根。分位數型以中位數為中心，尺度取 max(1,(q90−q10)/2.5631)。後者為分位距尺度，沒有假設資料一定服從高斯。對稱協方差算子在兩個正交座標間共變。逐方向標準差或分位距則依基底而異。
* B2 只為每個尺度估一個純量。B3/B5 先在通道上校準，再作相同的單尺度分數正規化。主讀出把已白化殘差逆投影，重疊窗先作帶符號平均再取絕對值，以保留空間峰點。E 前綴讀出直接使用 sqrt(S/d)，S=||T(r−m)||²，將同分數填入整窗再平均。單尺度正規化使用驗證正常分數第 95 百分位；逆投影設下限 1，能量讀出下限 1e−10。兩類讀出內的競爭方法均共享其規則。
* 步長 4；全圖 640×640，中心從 5 起算；有效區域 [12,628)² 分成互不重疊的 11×11 格。每格只留一個峰，沒有額外跨格 NMS。對位移量映回原測試圖；峰點在框內且一對一最大配對成功算命中。誤報包含框外及重複警報。Precision=命中框數/警報數；FP/Image=(警報數−命中框數)/圖數。沒有像素級實圖真值。
* 驗證門檻在 ≤0.5 FP/圖預算中最大化命中，同命中數選較少警報。鎖定後直接掃歷史圖。曲線操作點用歷史標註另選，僅描述排序。每輪 bootstrap 對兩方法使用相同來源或影像，曲線點重估門檻，鎖定點則固定。來源僅四群，區間為探索性百分位區間。
* B4 啟動條件未達。B3a 在驗證兩群分別命中 11 與 10 框，B2 為 16 與 14 框。只開發至 B3/B5。
* 來源資料夾涵蓋現有 DeepPCB 的 11 群。184 個 ID 不重複，各群只屬於一個切分。298 張使用影像無跨集合完全相同像素，32×32 縮圖之跨組最小平均絕對差 33.22/255。感知相似度只是代理，沒有逐片實體板 ID。原資料官方 README 註明測試圖有人工補入的缺陷。
* 受控測試以單一對應中心、三尺度共有的 7×7 區域評分，與整圖掃描另列；刪除該區內實際改動為零的正例。每個確有改動的案例配同位置正常擾動負例，AUPRC 的正類比例為 1/2。以驗證正常 patch 決定 1% 門檻，同時提供歷史合成曲線在實際 FPR≤1% 的召回。像素 IoU 以驗證正常像素分數 q99 定閾值。

## 查證入口

| 檔案（results/） | 用途 |
|---|---|
| metrics、cases、strata、froc.csv | 驗證與歷史，逐方法、逐圖、逐框索引；類型 1 開路、2 短路、3 缺口、4 毛刺、5 多銅、6 針孔 |
| overlap、bootstrap.csv | 成對新增、流失、共同框，影像／群組重抽 1,200 次 |
| pred/ | 所有方法在每格的分數、峰位置及對位偏移 |
| highest_outside_box、locked_peaks、misses.csv | 每圖最強框外反應、所有出警位置及漏掉的框 |
| real_score_distributions、distributions、synthetic_cases、synthetic、synthetic_fpr.csv | 框內外峰值、合成正常及加瑕疵分布、三切分逐 patch、真實修改面積分層 |
| channels、calibration_sensitivity、normalization.csv | 各通道正常殘差中心與尺度，排除能量極值及按驗證群分別估計的敏感度 |
| manifest_audit、near_duplicate、source_audit、reproduction、identity.csv | ID、群與雜湊，前版程式與結果核對、逐圖重現及代數誤差 |
| timing、cost、identity.csv、model_*.npz | 全流程與逐方法計時、峰值記憶體、模型與重訓時間 |

三尺度重新估基底、重訓兩套 Ridge 與校準合計約 0.078 CPU 秒（已載入合成陣列，省略生成、I/O）；所有方法一起掃圖的程序峰值約 466 MiB。分方法 cost.csv 以同程序依序量測，RAM 欄是累積高水位，不可用來排名方法。三個壓縮模型共 2,829,156 bytes，內有多個對照；部署單方法只需相應仿射係數與尺度常數。quantile 與 bootstrap 統計、機器規格會影響跨平台最後小數位及時間。
