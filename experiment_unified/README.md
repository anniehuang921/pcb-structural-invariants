# experiment_unified · CPU 重現指南

本目錄提供封存核對、以既有模型重畫圖、從原始資料重新訓練三條路徑。[主文及補充表圖對照](TRACE.md)和[實測範圍](TESTED.md)記錄各自能驗證的內容。以下命令從 repo 根目錄開始。重新訓練不需要歷史 Google Drive 壓縮檔。

## 1　只核對封存結果

```sh
cd experiment_unified
python3 verify_archive.py
```

以 Python 3.12 標準庫檢查 manifest、群組和解碼雜湊交集、RC6 模型檔、逐圖 TP/FP、驗證門檻、RC7 合併表、預算格點和逐框交集。保持 assert 開啟。這是跨檔一致性檢查，並未從逐像素分數重新決定框配對。完整逐圖排序 NPZ 和密集快取不在 Git，須走第 4 節重新產生。

## 2　準備資料及執行環境

若已進入 experiment_unified，先回到 repo 根目錄。以下預設同一個 Bash 工作階段、全新外部目錄及 macOS arm64。原環境 Apple M6、Accelerate、Apple clang、Python 3.12.16、NumPy 2.3.5、Pillow 13.0.0。製圖另需 ReportLab 4.4.10、Ghostscript 的 gs、STHeiti Light 和 Medium 字型。C 動態庫由 cc 編譯。其他平台需調整字型、共享函式庫及 ru_maxrss 單位。不要用 Python -O。圖表以 CSV 和程式為準，歷史 PDF、Excel 排版不參與重跑。

```sh
export WORK="$(mktemp -d)"
git clone https://github.com/tangsanli5201/DeepPCB.git "$WORK/DeepPCB"
git -C "$WORK/DeepPCB" checkout --detach 08e98c4db5922613fb97176eb3d6497d48260cb1
export PCB="$WORK/DeepPCB/PCBData"
python3.12 -m venv "$WORK/venv"
source "$WORK/venv/bin/activate"
cd experiment_unified
python -m pip install -r requirements-figures.txt
command -v cc && command -v gs
```

[DeepPCB 上游固定版本](https://github.com/tangsanli5201/DeepPCB/tree/08e98c4db5922613fb97176eb3d6497d48260cb1) 必須是乾淨 Git checkout，勿只下載 ZIP。圖片保留於專案之外。ID 以字串讀取，保留前導零。

## 3　只重畫圖或重做資料稽核

在第 2 節的 experiment_unified 內執行。第一行只畫數值曲線。第二行包含第一行，另讀官方影像和封存權重，重建圖 3、S3 和 S5。圖檔輸出位置見 [TRACE.md](TRACE.md)。

```sh
python3 plot_curves.py
bash figures.sh
```

單獨稽核會重寫副本內的 manifest 衍生表，故在新副本執行。七個雜湊含舊候選稽核陣列，原陣列由程式重建。此處 run.sh 接收資料庫根目錄，模型的 PCB 變數指下一層 PCBData。

```sh
cp -R . "$WORK/audit-copy"
(cd "$WORK/audit-copy" && bash run.sh "$WORK/DeepPCB" && shasum -a 256 -c audit/replay.sha256)
```

## 4　完整重跑

從第 2 節結尾接續。新目錄須尚未存在，位於 repo 外。建議準備至少 50 GB 可用空間，大小依快取及平台而異。

```sh
export RUN_DIR="$WORK/new-run"
bash replay_all.sh
```

[replay_all.sh](replay_all.sh) 複製專案到 RUN_DIR/experiment_unified，驗資料後將三版舊 results 與權重分開封存，依序執行以下步驟。請檢查退出碼及各子程序 log。若重試，另指定全新 RUN_DIR。

1. [dense/reproduce.sh](dense/reproduce.sh) 重建 11×11 與多尺度 Ridge、正常校準、步長與聚合消融、配對評估和計時。先跑 validation 再跑 test。保留 dense_maps 和 s2 逐圖 NPZ 給後續比對。
2. [rc6_run/execute.sh](rc6_run/execute.sh) 依照 RC2 座標擬合中央預測，七個模型分開計分，以 context_maps 作快取。此版 A6 僅學習乾淨正常窗，沒有合成瑕疵分類器。
3. [rc7_fusion/run.sh](rc7_fusion/run.sh)、[finish.sh](rc7_fusion/finish.sh)、[extra.py](rc7_fusion/extra.py) 沿用 dense 的已擬合模型，重算尺度圖、校準、融合、評估及 1/2/5 預算區間。RC7 對 S7/S11/S13/A3 的逐圖排序及浮點分數做嚴格相等檢查。若有差異先查 BLAS、解碼器及同分排序。
4. 新數值見各自 results 子目錄。plot_curves.py 讀新曲線。圖 3 和 S3 的歷史重建另走第 3 節，包含原始基底雜湊檢查。不同版本的特徵向量符號可能不同，勿把新模型當成原權重。

## 資料與限制

[protocol/manifest.csv](protocol/manifest.csv) 的 official 保留官方來源，role 決定研究用途。上游 1,500 對中排除重複 3 對及先前探索 98 對。自訂切分含官方 test 來源的正常模板，不可當成官方 1,000/500 benchmark。

| role | group 尾碼 | 用途 |
|---|---|---|
| fit | 00041、13000、20085、44000、50600 | 938 張正常模板，不讀相應瑕疵圖或框作學習。按 ID 的 SHA-256 排序從第 0 項起每五取一作 cal，餘 750 張擬合，188 張校準。兩者同來源池、ID 互斥 |
| validation | 77000、92000 | 227 對、1,218 框，valGT 門檻用真實框 |
| test | 12100、12300、90100 | 234 對、1,467 框，已重複探索的歷史評估 |

重現此切分請沿用 fit_only.csv、cal_only.csv 及 split_manifest.json。若另做新切分，需另開實驗版本，先排除近重複、按來源分群，再重建白名單、manifest 雜湊及評估分母。腳本有固定群組、樣本數和校準名額斷言，沒有通用 split 參數。來源群互斥不保證電路版型完全不同。

**模型與 seeds**　[protocol/config.yaml](protocol/config.yaml) 是 Stage 0 歷史設定，fixed_center、approved_for_scoring 與 A6 欄位只描述當時稽核。實際方法以各版腳本為準。P0 使用 Pillow L、640×640、float32 除 255，保留官方配對座標，不追加配準。只有差分和 SSIM 等配對基準直接比較兩圖，Ridge 和中央預測計分使用待測圖本身。

- RC2 以 20261214 選每張 76 個訓練窗，共 57,000 個。整窗恢復用 ±2 px 範圍位移與亮度 −4/0/+4 的輸入預測乾淨目標，平均損失 Ridge 係數 4/255²。完整正交 Saab 與像素 Ridge 在相同懲罰、截距及樣本下等價。
- 正常校準以 20261215 生成 188 × 25 組，兩軸各 −2 至 2 px，亮度隨機取 −4/0/+4。用第 2,351 大警報分數上方的相鄰浮點值，限制合計最多 2,350 次。人工情境無法替代實拍正常重拍。
- RC6 遮去 11×11 中央 3×3，輸入 112 維，輸出 9 維。a 是 Ridge，b/c 是像素或正交 Saab 的 64 單元 ReLU MLP。尾碼 0/1/2 順序為 20261217/18/19，配對初始化，Adam 0.001，batch 256，30 epochs。正常擾動只用於這一版的校準，訓練保留乾淨中心。
- RC7 以正常 P95 正規化後在同座標融合。A3 平均，Max/Med/Min 分別相當於至少一、二、三尺度達同一分數門檻。Joint 使用正向偏差與收縮共變異數。每法另選門檻並做 NMS，最終警報不必互相包含。
- Bootstrap 使用 20261216、5,000 次配對重抽，image 和 group 分開。只有三個歷史群，群組區間僅供探索。CPU 每工作程序限制一條 BLAS 執行緒，校準及推論可多程序，單法計時另量。不同步長包含不同實作，O1 使用 FFT。

**指標**　中心有效區 [12,628)² 的每一像素均可報警。按分數降序，再按列與欄，歐氏半徑 ≤11 px 抑制。框採半開座標，點在框內才可匹配，逐圖最大基數一對一，重複與框外點均計 FP。Recall=TP/框數，FP/Image=未配對警報/影像數。curve 是回顧式門檻掃描，同分整批納入。normal 與 valGT 在評估前固定，後者用驗證 GT。Top-K 另列。GT 框非像素遮罩，DeepPCB 含人工添加的缺陷，不能把結果外推至實際工廠微小缺陷、能耗或外部泛化。
