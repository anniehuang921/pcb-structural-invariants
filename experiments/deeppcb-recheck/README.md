# DeepPCB 第二輪重現附件

實驗設計的 Markdown 在執行前封存。summary.json 記錄其 SHA-256。執行後的探索壓測增補見 Analysis_Addendum.md。results 中有鎖定門檻、逐圖結果、固定分數曲線、全部候選點、對位統計、壓測與執行紀錄。程式與資料清單相互對應。資料檔來自 DeepPCB 官方版本，附件不分發原始影像。

用 Python 3.9–3.12 在解壓目錄執行：

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r source_bundle/prior/requirements.txt
(cd source_bundle/prior && python fetch_data.py)
PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -W error recheck.py source_bundle/prior new_results
```

若網路無法取得官方檔案，也可以將同一版本的 PCBData 放在 source_bundle/prior/data，再用下載程式核對 412 個 Git blob 雜湊。原先 105 個地標 CSV 已隨附，不必先重跑第一輪。輸出目錄需使用新名稱。計時會隨硬體與負載變化。

程式代號 raw、global、local 分別指原配對、整張平移、再加局部對位。rms 是差值平方平均後開根號，proj 是扣除模板梯度方向，svd 是扣除由訓練資料估計的正常差值方向。末尾數字表示視窗邊長。
