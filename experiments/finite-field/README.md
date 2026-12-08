# 有限體伴隨式交集與 PCB 瑕疵定位

[中文三頁圖解](Finite_Field_POC.pdf) · [英文論文草稿與推導](manuscript.md) · [實驗設定與成功條件](protocol.md) · [逐圖預測](results/e3_images.csv)

**研究結論**：完整枚舉時，行與列的餘數可以唯一辨認單像素改動。加入正常變動後，要求不同規則共用同一個解釋會排除真解。11×11 在 24 對 DeepPCB 測試圖上的 164 個框中未命中；逐窗稽核顯示瓶頸在字典與正常模型的相容性。此處的「微小」僅能直接用合成注入的像素數驗證。這一輪完全使用 DeepPCB 與合成資料。

## 資料流

原始配對 → 無標註地標估計 → 評估保留原圖、整數修正、次像素修正 → 插值、量化 → 共用座標切窗 → 計算有限體伴隨式 → 列出與正常擾動相容的候選 → 發出警報 → 事後用待測圖座標的標註評分。正常模板分三批各 12 張，分別估容忍集合、選警報門檻、查獨立正常誤報；這三批待比影像均由模板模擬生成。瑕疵測試是另三個資料夾各八對，每對包含模板與待測影像，24 對共 48 張。

## 哪個問題看哪份數據

|問題|紀錄|
|---|---|
|行列能唯一定位嗎？重複檢查有用嗎？|[單像素窮舉](results/e1.csv)|
|正常變異會排除真解嗎？|[分情境統計](results/e2.csv)、[逐案](results/e2_cases.csv)|
|實圖哪些方法有用？尺度會改變結果嗎？|[完整比較](results/e3.csv)、[門檻](results/cutoffs.csv)、[字典建置成本](results/index_build.csv)|
|哪些視窗連候選都沒有？|[失敗分解](results/dictionary_audit.csv)、[標註框尺寸](results/box_sizes.csv)|
|如何決定對位與量化？|[修正前後](results/registration.csv)、[各圖地標 P90 與 1–5 px 分布](results/registration_quality.csv)、[量化次序](results/rounding.csv)、[已知瑕疵有沒有被抹去](results/injection_preservation.csv)|
|樣本是否獨立？|[來源與雜湊](results/manifest.csv)、[跨資料分組縮圖比較](results/template_audit.json)|
|正常資料能否選 H？CPU 成本？|[候選斜率](results/learned_layout.csv)、[含對位的逐方法計時及記憶體](results/cpu.csv)|

![與標註框重疊的視窗](results/failure_counts.png)

## 重跑

使用 Python 3.12（本次 3.12.16 / macOS arm64）。在本 GitHub 專案根目錄取得獨立的資料副本，以下將路徑設為 /tmp/DeepPCB。資料檔及完整影像需依原資料集條件取得。

~~~sh
git clone https://github.com/tangsanli5201/DeepPCB /tmp/DeepPCB
git -C /tmp/DeepPCB checkout 08e98c4db5922613fb97176eb3d6497d48260cb1
cd experiments/finite-field
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python synthetic.py
python pcb.py /tmp/DeepPCB
python diagnostics.py /tmp/DeepPCB
python audit.py /tmp/DeepPCB
python bench.py /tmp/DeepPCB
python figures.py
~~~

舊版抽樣名單位於相鄰目錄 deeppcb-recheck/source_bundle/prior，請保留整個 Git checkout。逐圖 results/e3_images.csv 的 pts 是模板座標的 [score,x,y]，只有主尺度保存點座標。完整耗時見 cpu.csv；主比較表 cpu_wall_ms 是解碼與抑制時間（不含讀圖與對位）。同一處理器各方法分別啟動程序，無 GPU，未量功耗。索引未命中與可解釋為正常皆會棄權；前五名只從有警報的候選取最多五點。precision 遇到零警報留空。

中文 PDF 可用 ReportLab 與繁中文字型重建：python brief.py FONT.ttf。英文草稿原始檔為 manuscript.md，render.py 可輸出 LaTeX 稿。圖中綠框僅供事後核對，禁止用於估對位。單像素保留檢查、斜率選擇及逐窗稽核是主實驗之後的診斷。
