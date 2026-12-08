# Saab 特徵與幾何約束的獨立比較

完整單層 Saab、原六項檢查與幾何監督投影。預先設計見 protocol.md（c75c56c）；沿用 a094825。原始碼與 Drive 的 PCB_Six_Checks.zip 中 checks.py 完全相同。歷史 ROC/FROC 的資料定義見相鄰 vote-roc 資料夾。實驗以 DeepPCB 真實框為單位；缺少像素遮罩與物理線寬，不把全體框稱為 tiny。

## 重現

在完整 repository checkout 執行。CPU 參考執行為 macOS arm64、Python 3.12.16、NumPy 2.3.5、Pillow 13.0.0、ReportLab 4.4.9。請用可用的 Python 3.12 環境安裝對應版本。公開資料取自 tangsanli5201/DeepPCB，固定版本。
```sh
git clone https://github.com/tangsanli5201/DeepPCB.git /tmp/DeepPCB
git -C /tmp/DeepPCB checkout 08e98c4db5922613fb97176eb3d6497d48260cb1
cd experiments/saab-geometry
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python run_saab.py /tmp/DeepPCB
python supplement.py /tmp/DeepPCB
python audit.py /tmp/DeepPCB
python bench.py /tmp/DeepPCB
python -m unittest test_saab
python report.py /tmp/DeepPCB
```
製作中文 PDF 可設定 CJK_FONT 指向可嵌入之繁中字型 TTF。bench.py 的 RSS 為各方法獨立 Python 行程的高水位；resources.json 是整個離線實驗的高水位，macOS 以 bytes 報告。時間含對位、特徵與分數，不含讀圖、存檔與評估。C1～C4 一次並行計算。固定 11×11，未擴張至 21×21。

## 方法

- 12 張 fit 正常模板各選 512 格。單位 DC 向量為全一向量除以 11。用 Householder 取得正交補空間，在其中對中心化 AC 做 PCA，按變異數降序排列，再與 DC 合成 W。令 μ 為均值 patch 的 AC 成分，正向為 z=W(x−μ)+b₀。DC 偏置零，AC 固定 5610，足以涵蓋中心化 8-bit patch 的範數上界。model.npz 的 b 儲存有效截距 b₀−Wμ。無激活、多層或剪裁。降維逆轉換以平均 AC 補齊捨棄係數。
- A1 為 ‖Δz‖₂/11（原像素 RMS，為穩定等分排序取 9 位小數）；A2 為每通道除以 sqrt(1+正常配對差的平均平方) 後取 RMS。正常參考的差異由既有 repeat 函數人工生成。A_high/low 都保留 DC，其餘選最高或最低能量的 31 或 63 條 AC。
- B 完整圖邊緣複製補齊且與舊候選網格同相位，逐塊逆轉換後四捨五入、截斷至 8-bit，再呼叫舊 channels。H1 為模板可通路的損失比例；H2 為亮線匹配截面寬度改變；H3 為 1−局部相關；H4 為暗間隙匹配截面收窄；H5 為像素差 RMS；H6 為以模板梯度做局部有正則化的位移擬合後殘差 RMS。H2/H4 會使用跨 tile 的截面，所以須重建整張圖。完整基底下 H5 直接等價 A1。H3 可由兩邊各自的去 DC 係數還原相關（要處理零方差及均值偏置）；本輪用原程式評估。
- C1/C2/C3 分別合成直線局部橫斷、單邊寬度增減、相鄰兩線的間隙收窄。方向、線寬、位置與振幅變動。另造正常微移、亮度與雜訊。固定訓練 seed 571，每類 900 個；獨立種子 6812 每類 500 個用於辨識機制檢查。用目標 Δz 的非中心二階矩，對其他兩種瑕疵與正常擾動的二階矩加 100I，求前三個廣義特徵方向並個別歸一化。分數為三投影的 RMS，除以訓練正常尺度。C4 取三者最大。無須重建影像。比較同樣每類三方向的隨機正交控制。等能量測試先把每個非零輸入差正規化至 L2=1。C 使用真實像素空間以外的幾何監督，並沒有增加輸入資訊：hᵀΔz=(Wᵀh)ᵀΔx。線寬與淨距可因同一邊界移動產生相同 Δx，單看 Δz 無法永遠區分。
- 補充融合是看過主結果後的探索：以 fit 正常資料的 RMS 分別規一 A 與 C4，再逐位置取最大，不重調幾何檢查。單一隨機 seed 的結果不代表所有隨機模型。

## 分割、對位與評估

fit/cal/normal 各 12 對，依序取不同來源群。三組使用正常模板與人工重拍代理。原 24 對／164 框保留。另從官方 test 的 group20085 用 SHA256 排序選 24 對，排除現有 manifest 及較早 sample.json 的 ID，排除相同解碼模板。新增組 160 框；同一資料集與較早研究使用過的來源系列，不構成外部泛化證據。template_audit.csv 為新增模板對當輪舊 manifest 的 32×32 縮圖最小平均絕對差。條件式次像素對位沿用原程式，回到待測圖匹配前將中心坐標加回估計位移。無測試標註參與訓練及對位。

每圖 3136 個固定中心。Top-5 僅取正分，等分依原網格順序。偵測採中心落入半開標註矩形、逐圖最大一對一配對。Precision=命中框/警報；同框重複警報亦計 FP；Recall=命中框/所有框。ROC 是中心是否在任何框內的弱標籤。每個方法用 12 對模擬校準的第七高分作嚴格 > 門檻，平均不超過 0.5 個校準警報/圖。froc05 是實圖曲線上 FP/Image≤0.5 的最高可達召回，所有同分一起納入，與固定門檻 locked 是不同用途。FROC 輸出涵蓋每圖 0 到 5 個誤報及第一個超額點。原版 0/164 的有限體解碼器和本輪正交實數投影有不同的候選規則，不能直接歸因給 Saab。

## 輸出索引

results/metrics.csv（全部方法與三種操作點）、curves.csv（弱標籤 ROC、FROC）、increments.csv（C4 額外命中與失去的框）、joint.csv（同格觸發與框級互補）、hits.csv（逐框）、images.csv（逐圖）、registration.csv、manifest.csv、thresholds.csv、benchmark.csv。scores.npz 每個 ID 為一個候選×方法矩陣，欄序在 methods.json；coordinates.npz 及 labels.json 可還原每個警報。model.npz 保存實際投影與尺度。reconstruction.csv、impulse.csv、geometry_responses.csv、selectivity.csv 分別是重建、一像素保留能量、合成樣本反應、幾何選擇性。Saab_Geometry_Report.pdf 含結果與案例。

Saab 來源：Kuo et al., Interpretable Convolutional Neural Networks via Feedforward Design, https://arxiv.org/abs/1810.02786 。本實驗不使用其分類器。
