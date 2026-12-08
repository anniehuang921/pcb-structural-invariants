# 正常特徵恢復中的非線性與結構分區：DeepPCB 的受控比較

本實驗延續 matched-edge-motion，另建 nonlinear-adaptive-saab 分支。研究設計先見 Protocol.md。完整成績、失敗案例與建議見 Adaptive_Saab_Report.pdf。沒有修改先前實驗。

## 重現
從完整 repo 或附依賴的 ZIP 根目錄執行。DeepPCB 使用官方 commit 08e98c4db5922613fb97176eb3d6497d48260cb1。模型為 CPU NumPy float64，沒有 pooling。Python 3.12.16，NumPy 2.3.5、Pillow 13.0.0、ReportLab 4.4.9。中文報告可設定 CJK_FONT 至可嵌入的繁中 TTF。
```sh
git clone https://github.com/tangsanli5201/DeepPCB.git /tmp/DeepPCB
git -C /tmp/DeepPCB checkout 08e98c4db5922613fb97176eb3d6497d48260cb1
export DEEPPCB=/tmp/DeepPCB VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd experiments/adaptive_saab
python baseline.py
python models.py
python inference_new.py
python synthetic.py
python assess.py
python extra.py
python diagnostics.py
python details.py
python uncertainty.py
python verify.py
python report.py
```

## 三種恢復器及控制

每個尺度採用上一輪僅由 70 張 fit 模板學得的完整正交 U 與有效 bias b。原始 sample.json 決定資料與 ID。fit、validation、historical test 分屬 5/2/4 個群。訓練輸入為每個 fit 模板 76 個含人工擾動與局部變化的 patch，目標都是未擾動的乾淨模板。Ridge 使用中心化後的平均平方誤差、λ=4 與未懲罰截距。既有四種合成影像、精確 mask 及生成器沿用 saab_tiny_defect 的資料包。對位使用 finite-field/registration.py，幾何估計不使用 GT。

* **M0** 完整 Saab、全域 Target A Ridge。baseline.py 實跑原始 Saab，在 74 張圖逐格驗證峰值與座標；diagnostics.py 確認固定預算命中的 92 個框 ID 完全相同。線性模型推論時可精確摺合為像素仿射運算，成本表使用這個實作。原本完整基底與兩套係數仍可檢查。
* **M1a/b/c** 中心 μ 為 fit 乾淨特徵均值，τ 來自 40 張獨立驗證模板的人工正常擾動絕對偏差。a 用 pooled 95 百分位與 α=1；b 每通道 95 百分位、α=1；c 同 b，依合成缺陷及正常擾動的能量比排序設定 α=2rank/(d−1)，rank 從 0 起。φ 只增強輸入，Ridge 預測原始正常特徵，殘差為原始 z 減預測。scale 為線性正常標準化；linear_gain 用 c 的 α 但無折點；pixNL 在像素座標獨立估中心、門檻及排名，使用同容量 Ridge。數值等價檢查包含 α=0。訓練包含零實改案例，詳見 edits.csv。均值/偏差反映跨位置混合的正常分布，不等同於單一位置的重拍噪聲。
* **M2a/b** 從正常模板中心 3×3 與灰階 128 門檻判斷同相亮/暗，分為線內、背景；有混合邊界時用窗口梯度張量的小/大特徵值比 ≥0.2 標為轉角代理，其餘為線緣。這是影像幾何代理，未驗證電氣連通或反相板型。M2a 合併平坦兩類，另合併邊緣與轉角；M2b 採四類。每類樣本小於 2d 時併回全域模型。四類模型也在像素座標獨立求解（M2_pixel）。intensity 為非幾何平均亮度分群；shuf 是位置雜湊產生的偽隨機分派。兩者依真正訓練分區的各類樣本數排序分割，使用完全相同的 fallback；推論以 fit 的切分點個別分派。僅亮度分群仍可能與幾何相關。alarm_context 的方向/相位/一致性是警報點附近模板的描述，並非所有覆蓋窗都被分到該類。
* **M2c** 每尺度先在所有重疊窗中平均帶符號逆投影，再取絕對值；依獨立正常驗證 patch 的 |殘差| 第 95 百分位（下限1）校準。主要融合是三尺度等權平均（等同原始分數依正常尺度倒數加權）。multi_max 為三尺度中最高者，multi_agree 為最低者，超門檻代表三者皆超門檻。multi_globalbase 使用同尺度相同融合而不分結構；multi_distance 為配對模板 Saab RMS（等價像素 RMS）；multi_pixelsbase、multi_intensitybase、multi_shufbase 為相應的三尺度控制。正常尺度使用 patch 統計，不保證實圖分數轉移。
* 訓練資料種子 20261209；17、91 為主訓練模板有放回重抽、重新擬合 Ridge 的穩定性診斷。沿用同一基底與正常中心/門檻；c 的能量比在重抽資料重新計算。這是在有限模板上的敏感度，非三個獨立資料集。模型檔包含所有變體、門檻、正常均值、α 與偏置。
* 所有尺度使用原始 640×640，中心軸 5,9,…,633，無增加候選位置。邊界只在 13×13 首格補值，評估裁去邊界。格點峰值四捨五入至 7 位；原重現檢查獨立以舊精度執行。所有方法最後皆有 3136 個 11×11 警報格，格內一個峰點。每個點與每個真實框最多配對一次。FROC 上整批同分候選共同進入，不內插到 0.5 FP/Image，故不同方法有時用不完預算。驗證門檻含臨界同分，最多 20 個未配對候選；同命中取少報。ROC/AP 為共同格中心在框內的弱標籤；FROC 使用預測峰點。面積以 (x2−x1)(y2−y1) 計，非 pixel mask。
* E2 為公平比較所有尺度，單一已知 patch 中央共同的 7×7 作峰值分數，僅納入 joint mask 有實際改動的 1286 對。每對都與同一模板的正常擾動相比。已驗證前景連通分量改變的 break/bridge 在 topology.csv，原始弱對比形狀不保證電路斷開。等能量診斷在 11×11 比較同面積、同對比的剛體平移與局部缺料，已知位置。測試形狀是簡化的幾何圖樣。stress.csv 對 8 張模板模擬 16 個條件，使用獨立驗證鎖定門檻。沒有真實正常重拍。
* 以圖／來源群為單位配對重抽。paired.csv 是在既定門檻下的差；reestimated_froc_ci.csv 對每次重抽重新計算 FROC 的 0.5 預算操作點，保留同分群、重新計算影像分母。只有四個歷史測試來源群。
* E4 在 Apple M6，BLAS 請求單執行緒，不量測用電。bench.csv 獨立行程／10 張實圖。模型大小為推論權重 bytes（不含 Python/zip 標頭）；fit.csv 是各 Ridge 擬合 CPU 時間，不含既有基底與資料生成。microbench.csv 是獨立的整批診斷，分開編碼/閘門、恢復、逆轉換；線性摺合後沒有獨立編碼與逆轉換階段。timing.csv 拆出讀圖、對位、提取、計算與重疊融合。低維不是本輪變項，不推論低維成本。
 
## 輸出
results/pred 的每個 ID 都含 scores（s）、格內位置（o）、對位偏移；方法順序見 names.json。metrics、froc、cases、strata 為完整指標、曲線、逐案配對與類型／面積／來源細分。paired、overlap、reestimated_froc_ci 為增失框及配對不確定性；registration、registration_strata、stress、activation、retention、synthetic、equal_energy、topology 與 alarm_context 為相關診斷。failure_cases.csv 記錄鎖定門檻下的框外警報與漏檢；重複配到同一框的額外警報已計入總 FP。report.py 可再製圖解報告。研究結論限於可取得的版型與歷史評估。

registration 的 after_p90 是原估計地標向量扣除已施加平移後的剩餘量，非重新拍攝的量測；audit_mae_after 則在修正影像上重新計算。沒有校準實拍正常重複影像、低維 CPU 消融或 robust covariance 的實驗，因此不能將落差單獨歸因給共變異數估計。
