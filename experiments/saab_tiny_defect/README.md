# Tiny-Defect-Aware Saab Feature Enhancement and Reconstruction

獨立、單層、CPU 的 DeepPCB 定位實驗。主問題是特徵座標在相同容量、監督資料與誤報預算下的增益。預先封存的設計與三輪角色審查在 Experiment_Design.md；種子和基本配置在 config.json。報告 Research_Report.pdf 說明可支持及應停止的主張。未使用 GF syndrome，也未重新訓練現有 H。

## 重現

從完整 Git 分支執行。所有讀取實際使用的檔案也包含於重現包。資料來源固定為 DeepPCB 08e98c4db5922613fb97176eb3d6497d48260cb1。Python 3.12，NumPy 2.3.5，Pillow 13.0.0，ReportLab 4.4.9。PDF 須可嵌入的繁體中文字型。CPU 使用 Apple M6、12 核機器；BLAS 設定一執行緒，以下 CPU 時間是行程時間。
```sh
git clone https://github.com/tangsanli5201/DeepPCB.git /tmp/DeepPCB
git -C /tmp/DeepPCB checkout 08e98c4db5922613fb97176eb3d6497d48260cb1
export DEEPPCB=/tmp/DeepPCB VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd experiments/saab_tiny_defect
mkdir -p results visualizations
python -m unittest test_restoration
python fit.py
python real.py
python evaluation.py
python stress.py
python diagnostics.py
python compare.py
python topology.py
python validation_transfer.py
python report.py
```
可設定 CJK_FONT 指向 TTF 檔。目前樣本分割包含已探索過的 74 對；不是外部驗證。

## 方法與限制

- 11×11、完整 121 維。用固定均勻 DC 與正交補空間 PCA 求 U。Saab 模型儲存有效偏置 b（含移除 AC 均值的截距），AC 的 adjusted bias 為 2×255×w。無池化。影像不縮放；視窗每 min(4,max(1,w//2)) px 放置一次，全尺度有重疊。這是滑窗取樣，非每個中心均編碼。每張 640×640，評估區由 (12,12) 起切 56×56 個固定的 11×11 空間格，右與下多餘邊界捨去。各方法每格最多一個候選。中心法在真正的視窗中心賦分，逆投影法將所有覆蓋窗的帶符號殘差平均後取絕對值，再取格內峰點。分數取小數 8 位，等分依列序排序。
- 合成的 17×17 外部區域提供幾何及平移邊界，六尺度從相同樣本中心擷取。訓練／校準／測試各用獨立模板與種子。陣列 images 的順序為 clean、nuisance-only、defect-only、joint。mask_e 與 mask_joint 記錄實際量化後的改動；報告 E1 僅取 11×11 內非空 joint mask。低對比幾何形狀標籤代表施加的灰階足跡，單憑形狀不能保證線路真的斷開。額外拓撲挑戰在保留模板上顯式驗證二值 4-連通分量增減，並保存 mask；僅表示局部影像連通性。斜向位移的像素值是每軸分量，位移向量長度為分量的根號二倍。合成擾動各次採一種類型，與瑕疵同時存在時先擾動再加入瑕疵。未模擬所有拍攝過程。
- 全域 affine Ridge 以樣本平均中心化後擬合，截距不懲罰，法方程為 (YᵀY+nλI)W=YᵀT。正交基底使未限制的像素與 Saab Ridge 等價。Target A 去除正常擾動與瑕疵；Target B 僅去除瑕疵。各自從獨立法方程訓練，並逐尺度檢查逆轉換及跨座標預測誤差。
- B0 成對像素絕對差。B1 沿用 six-checks H6 的公式與正則化常數，改用本輪共同的重疊視窗；H6 使用模板水平／垂直梯度擬合殘餘位移。B2 只看待測特徵至正常均值的對角高斯距離。B3 與 M1 分別在像素、Saab 做完整 Ridge。M2 用正常差值通道尺度標準化；M3 用 R 最高的 k=round(w²/4) 個成對差值通道算 RMS。同 k 對照按最大或最小通道變異數（含實測 DC 變異數）選擇，或依固定種子隨機選擇。M4 在相同 k 個 Saab 座標學 Target B，再將殘差逆投影。M5 在 k 個像素位置用相同 R 排序，學同樣大小的 Target B Ridge，未選位置殘差為零。11×11 的 k=30。單張復原器 B3/M1/M4/M5 不讀模板做分數；所有方法共享配對對位。
- 每張校準模板模擬一次拍攝變動，以第 21 高候選為門檻，嚴格大於才報警。測試真實框採半開範圍、中心在框內、最大一對一匹配；重複警報也計 FP。locked 是可事先選出的門檻；froc0.5 是看完標註後沿曲線取得的操作點。Top-K 沒有分數門檻但須正分。不同輪候選與舊 IoU 方框實驗不同，不能直接比較。合成 E1 使用相同 patch 的正常擾動與加瑕疵版本，AUROC/AP 為等權正負樣本；AP 的機會水準是 0.5。synthetic_metrics 的 recall/FPR 使用校準門檻，fixed_fpr.csv 另列回溯的實測 FPR ≤1%。合成 IoU 用正常校準像素的 99 百分位，中心法只畫中心一點。peak_error 是預測峰點到最近真實改動像素的歐氏距離。
- 快速壓測 8 對，每個來源 2 對，含無擾動與 15 種擾動。先對原圖擾動，再重新檢查對位，最後把位置換回原 GT 座標。合成定位另外用低對比 3×3 區塊，分別報已知附近 ±12 px 與全圖的定位誤差。無獨立實體正常重拍。不同尺度的視窗步長也會改變成本及定位，消融屬於整個配置；不能將差異全歸因於大小。
- 耗時含哪些步驟：fit.csv 是單尺度基底、通道分析與復原器擬合，不含資料生成。cost_*.csv 拆出逐圖對位／打分，real 主尺度同時計算整組方法。method_benchmark.csv 是各法分開的端到端 CPU（對位與打分，不含 I/O），取 15 張測試圖中位數。scale_benchmark.csv 以同一真實圖比較相同的五項輸出、各尺度分開行程，含 Python 執行環境高水位。dense_feature_MiB 為完整展開特徵矩陣的理論大小；實作分批處理。未量測用電。

## 資料與圖表

results/pred_w/ 每個 ID 的 NPZ 保存方法×格子的分數及 0..120 的格內峰點偏移，shift 轉回待測影像座標，欄序見 methods.json。split_audit.csv 含原始檔名、雜湊與跨組最近模板；leakage.json 含已用影像的精確與縮圖重複檢查。real_cases_w.csv 含每對圖每個方法的匹配框索引，real_metrics_w.csv、froc_w.csv 為尺度結果。paired_w.json 支援比較命中交集。synthetic_*.npz、synthetic_*.csv 保留四種影像與 mask、生成位置及參數。synthetic_case_scores、synthetic_metrics、fixed_fpr 記錄逐例及分層合成結果。channels_w.csv 是各 filter 的反應及形狀別能量比。stress_cases、stress、topology_* 是壓力與拓撲補測。mapping_decomposition 固定警報排序、交換格內位置，用來區分「找對格子」和「格內位置有改善」。所有數字均由程式計算。

## 與文獻的關係

| 論文 | 查核與本實驗的用法 |
|---|---|
| [AnomalyHop](https://arxiv.org/abs/2105.03797) | 官方 BinWang28/AnomalyHop 的 src/main.py（8e6b1c5）估多層特徵的協方差與 Mahalanobis 距離。本案 B2 用單層、全域、對角近似，是 inspired baseline。 |
| [Green Steganalyzer](https://arxiv.org/abs/2306.04008) | 微弱像素變化和位置反應啟發通道診斷。未核實作者公開實作，沒有使用其分類器或宣稱複現。 |
| [TGHop](https://arxiv.org/abs/2107.04020) | 前向與反向 Saab 的文獻依據。未核實可重用的官方程式；本案只做局部殘差的正交逆投影。 |
| [DSR](https://github.com/VitjanZ/DSR_anomaly_detection) | 官方方法在量化特徵空間合成與重投影。本案以配對監督的解析 Ridge 估正常，無量化字典與神經解碼器。 |
| [RealNet](https://github.com/cnulab/RealNet) | 官方方法包括合成異常、特徵選擇及重建。本案用可記錄像素遮罩的指定改動與能量比，未重用 diffusion 或預訓練網路。 |

可檢驗的貢獻限於受控制的座標系、通道選擇、恢復目標與逆投影比較。這些元件的組合不足以建立方法原創性。

補充 validation_transfer.csv 使用 40 張真實驗證圖的 221 個框選門檻（0.5 FP/圖內命中最多，若同分保留警報較少點），再固定到 74 張測試圖。此為看過主結果才加入的分析。合成挑戰同時改變位置與振幅，所以不足以單獨識別這兩項變化的因果效應。
