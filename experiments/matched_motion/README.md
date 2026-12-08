# 在相同像素變化量下測線路兩側的共同移動
Design.md 為主實驗預案。CPU，Python 3.12、numpy 2.3.5、Pillow 13、ReportLab 4.4。沿用 DeepPCB commit 08e98c4db5922613fb97176eb3d6497d48260cb1，70 張模板已建立的完整 Saab 基底、40 對驗證、74 對歷史測試。H 不需要擬合。設定 DEEPPCB 指向官方 checkout 後，從本資料夾執行：
```sh
export DEEPPCB=/tmp/DeepPCB VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python run.py
python audit.py
python report.py
```
可用 CJK_FONT 指定中文字體 TTF。RMS 是對位後同格 121 個灰階差的均方根；Saab 是同一差值經完整正交矩陣後的均方根。whole 把全格二值像素的淨增減量除以絕對改動總量，再乘 RMS。H 先按模板指定的方向逐截面算淨增減量，取各截面絕對值後再相加，除以有效截面的改動總量，再乘 RMS。兩者的分母為零時回退 RMS。這些是非線性、以模板為條件的規則。只有兩側可見且觀察範圍涵蓋平移後的線路時，純平移才保證截面寬度不變。無法判定沿著線路方向的等寬形變。整格灰階平均差與本實驗 whole 的二值比例並不相同。
   
機制模擬因等面積限制，排除寬 4 且位移 2 的組合。60 個確定性配置不等同 60 個獨立採樣產品。缺料與等量增減均逐對核對改動像素數、灰階對比與 RMS。shift_notch 與 jog 為額外壓測，不作同能量主比較。audit.py 在看過覆蓋率後增加：每張歷史測試模板最多隨機抽 8 個適用格，使用二值模板與相鄰一像素真實模板視野合成平移，以連通的缺料區配對相同 1–25 像素改動；無法構造者跳過。此補測未使用瑕疵標註來生成樣本。
   
門檻包含臨界同分（等價於嚴格大於下一個可表示的較小值）；同分整批計入，GT 框內中心一對一配對，框內重複亦計 FP。正常壓測中 Saab 得分直接使用已驗證的等價 RMS。正式測試影像另外實算 Saab。官方待測影像含人工增補瑕疵，未區分自然與人工成因。
   
results/mechanism.csv 為同能量逐案，template_injections.csv 是模板注入補測，scores.npz 每 ID 有四方法分數及是否適用（每列 3136 格），registration.csv 含對位及適用範圍。metrics.csv 分別列驗證、鎖定門檻、共同基準門檻及回看 FROC 的結果；cases.csv 含逐框命中索引、來源群與瑕疵類別。subgroups.csv、coverage.csv 及 normal_stress.csv 報告分類、有效區域與純平移誤報。
