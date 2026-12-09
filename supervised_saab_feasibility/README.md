# 監督式配對特徵差分的 PCB 瑕疵定位可行性

閱讀 Supervised_Saab_Report.pdf。主比較使用驗證選定的模型及封存的新影像 ID。S0 共用候選、S0 原生峰、直接配對差分、三種表示與弱監督分類器均保留。舊研究目錄維持原樣。完整數據存於 results，模型於 models，文獻來源見 related_work.md。

## 重現順序

使用 Apple M6 CPU、Python 3.12.16、NumPy 2.3.5、Pillow 13.0.0、ReportLab 4.4.9、pypdf。固定資料版本及 seed。從 repo 或重現包根目錄啟動；/tmp 中的中介陣列需約 0.5 GB。正式執行不要同時寫入同一套中介檔。
```bash
git clone https://github.com/tangsanli5201/DeepPCB.git /tmp/DeepPCB
git -C /tmp/DeepPCB checkout 08e98c4db5922613fb97176eb3d6497d48260cb1
export DEEPPCB=/tmp/DeepPCB OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
cd supervised_saab_feasibility
python common.py
python prepare.py
python learn.py
python inference.py validation
python evaluate.py validation
python inference.py test
python evaluate.py test
python analysis.py audit
python analysis.py
python validation_extensions.py
python report.py
```
PDF 字型預設選 macOS 本機的 cwTeXQHei-Bold.ttf，可用 CJK_FONT 指定其他繁中 TTF。analysis.py audit 會在舊 ZIP 存在時附加比對，省略該包不影響成績。原始官方圖像需另外取得。所有訓練與還原模型均已附上，可從 inference 步驟開始。validation_extensions.py 只在驗證組跑探索性補充，不開啟測試資料。

## 數學與評估

* 完整 13×13 差分已包含內部兩個較小視窗。以中心裁切 C_s、正交基 U_s 表示，每尺度差分為 U_s C_s(y−x)，偏置抵消。將 signed 投影接起後，線性 logit 可合併成單一 13×13 權重。內圈重複表示會改變隱含正則化；加入絕對值或 ReLU 後，可能改變排序。每尺度用所有訓練弱標註實例的單一 RMS 正規化，避免逐通道縮放破壞正交等價。附解析權重變換的單元數值檢查；有限次優化的獨立擬合只要求近似。
* S0 是僅從正常模板和人工擾動學習的 B2。新訓練組中 750 個模板提供 57,000 個合成訓練 patch；另 188 個模板估算各尺度正常殘差 q95。目標是乾淨模板，Ridge λ=4。沒有使用真實訓練瑕疵框。三尺度帶號重疊平均後取絕對值、各尺度校正後等權。Saab 分類器共用此訓練模板基底。
* 對位沿用設計，不讀 GT，檢查足夠地標、平移共識與保留地標的差分改善。每圖共 56×56 格，邊界 12 px；每格在全解析度找二值相位差 3×3 加總最高處，中心距離破同分，未經 GT 生成。共用候選的點分數不預測框。逆映射到原待測圖。S0_native 為另報的原生峰，S0_common、其餘方法候選完全相同。
* 正例每框至多一點，需要中心在框、7×7 支撐覆蓋率至少一半，且二值差非零。負例為擴框外三類正常區代理與局部差異最高點。資料只有框，負例可能含漏標缺陷。MIL 每袋至多八個候選，保留最高反應加隨機其餘點，負袋相同數量、同框尺度，在安全區抽樣。袋長遮罩不輸入模型。完整推論掃描所有 3,136 個格，不提供真實框。正負袋抽樣仍可能有內容偏差。
* 模型選擇僅使用驗證 0.5 FP/圖操作點，次序與同分規則見 evaluate.py。所有特徵、權重、分類器選項與驗證鎖定門檻見 models/catalog.json、stats.json、results/locked.json 與 learn.py。分類器以 logit 作排序和門檻。正負等權或均衡抽樣，輸出未作真實盛行率機率校準。S3 的 max/LSE 均為線性實例模型；不同訓練標籤粒度與 MLP 容量限制結論。
* 「點在框內」採左上含、右下不含；一對一最大配對，框外與重複警報皆計 FP。Top-K 每張取前 K，排序平手依格索引。FROC 與 PR 資料表記錄到 5 FP/圖的定位曲線；AUROC/AP 使用所有候選的「點在任一框」弱標籤，不能當成像素分割成績。FROC 門檻以 ≥ 觸發、同分整批納入，不強插值填足預算。歷史研究與原始 benchmark 的 mAP 不能直接相比。
* 影像與來源群 paired bootstrap 各 1,200 次、seed 1210；每次重估曲線門檻，鎖定門檻則固定。新測試含三個曾被探索過的來源群，並無全新板型或外部泛化試驗。僅保留集影像 ID 對過往 manifest 為新，官方資料含人工加入的缺陷。近似重複檢查為 32×32 縮圖像素平均絕對差 ≤2，無法排除同大板相鄰或部分重疊裁切。

## 檔案索引

| 檔案 | 查詢內容 |
|---|---|
| split_manifest.csv | 全部 1,500 對的 group、ID、原始清單、三條影像/標註路徑、去留原因、各類框數、解碼像素 SHA256 |
| results/*_metrics.csv、*_strata.csv | 全部方法的操作點、門檻、未配對警報、precision、Top-K，以及逐類、面積、群結果 |
| results/*_cases.csv、*_failures.csv | 逐圖警報數、命中框索引；主方法與基準的框外警報座標和漏框 |
| results/*_froc_pr.csv、bootstrap.csv | 按門檻的框召回、precision、FP/Image 與配對比較區間 |
| results/*_box_quality.csv、*_registration.csv | 框內未變比例、原圖對位診斷；相位變化為代理量 |
| results/fit.csv、*_cost.csv、s0_fit.csv | 參數量、權重檔大小、訓練與推論分段 CPU 時間、批次程序峰值記憶體 |
| results/exploratory_validation_only.csv | 受控 MLP 尺度、每尺度留 16 維比較、同抽樣方式下訓練/驗證差距 |
| results/orthogonal_identity.csv、candidate_coverage.csv | signed 權重換基等價及假設知道框時的候選覆蓋上界 |
| results/representation_controls.csv、results/group_type_counts.csv | 同分類器控制、依群和切分類型盤點 |
