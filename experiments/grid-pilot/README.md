# Learning Sparse Local Structural Constraints for Tiny Defect Detection

Mini_Thesis.tex 包含兩週試驗規格及論文稿。AI_Collaboration_Log.md 記錄 AI 實際參與、查核、修正與待研究者確認項目。

## 安裝與驗證

實測採 Python 3.9、macOS ARM64 CPU。依授權自行取得資料。每次實驗使用全新的輸出路徑。

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    python -W error -m unittest -v test_protocol

## MVTec AD

維持原目錄 train/good、test/<type>、ground_truth/<type>。Grid 已被專案既有 ResNet pilot 使用，適合探索。Cable 是預指定的確認類別，推論前保留原預案與資料來源。兩個類別分開 fit 與校準。

    python -W error run_mvtec.py /path/to/mvtec/grid grid_run
    python -W error run_mvtec.py /path/to/mvtec/cable cable_run --keep-maps

預設包含 10 個方法。可用 --methods sparse dense fixed median 跑主要對照。--keep-maps 保存原解析度內部 ROI 分數圖。輸出包括 split.json 的原圖 SHA-256、summary.json 的門檻、tiny 計數、pixel AP、正常測試 FPR 區間及 paired bootstrap，也包含各群組規則、null-space basis、gain、正常壓力測試和逐圖／逐區域 CSV。

Pixel AP 用固定 8,192 個對數分數切點近似。latency 只計分數推論。方案中的 MVTec FROC、跨 normal-fit 重抽樣的規則 Jaccard、peak RSS 與資料版次完整封存仍屬正式實驗工作。

## DeepPCB

先從作者 repository 確認 board、scan、layout group 與 bbox 端點慣例。確認同來源 tile、重疊 patch、近重複模板及同版型沒有跨角色。以可回溯 group 寫一份 CSV。檔案位置相對於 CSV。

    role,group,template,image,annotation
    fit,verified_board_A,train/00000001_temp.jpg,,
    fit,verified_board_A,train/00000002_temp.jpg,,
    test,verified_board_B,test/00000003_temp.jpg,test/00000003_test.jpg,test/00000003.txt

範例僅示範欄位。--bbox-end 依資料註記與官方評估程式確認後提供。

    python -W error run_deeppcb.py /path/to/pairs.csv pcb_run --bbox-end exclusive

程式阻擋跨角色群組與完全重複的解碼圖。近重複、tile 重疊及來源需在建立 manifest 時審核。輸出 class-agnostic bbox AP 與 FROC 代理，包含配對 ABS／XOR、配對固定／稀疏規則、單張稀疏規則。先以 24 個固定比例閾值抽取候選框，跨閾值相同 bbox 去重。分數相同時依圖與框座標排序，二值 XOR 容易產生 ties，正式比較應附 tie sensitivity。真實正常 FPR 需要獨立正常待測圖或正常對位對。此 runner 已通過核心單元測試，尚未在真實 DeepPCB 上執行。

## LaTeX 與繳交

Mini_Thesis.tex 是英文單欄正文，採講義指定的 arXiv preprint 格式。arxiv.sty 取自範本作者的 [原始 repository](https://github.com/kourgeorge/arxiv-style)，固定檔案 blob SHA 081d21c8a77f08d13db53ee7d04ce47b2569ab86。中文完整研究計畫見 Research_Protocol.tex。HW3_Status.md 逐項核對講義。

    python render_grid_table.py results_grid/summary.json Grid_Results_Table.tex
    latexmk -pdf -halt-on-error Mini_Thesis.tex

Overleaf 主文件選 Mini_Thesis.tex，編譯器選 pdfLaTeX。arxiv.sty 和 Grid_Results_Table.tex 放同一層。若重跑實驗，將表格產生指令中的路徑換成該次新的 summary.json。計時會隨硬體與執行負載變動。

第 13 週講義列 12/20 23:59:59 繳交。需附正文原始碼、編譯 PDF、可重現 repository、AI 使用反思與 5 分鐘影片。

## 資料來源

- [DeepPCB](https://github.com/tangsanli5201/DeepPCB)。
- [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)。Grid 沿用本專案既有 pilot 的本地版本，鏡像 [foersben/mvtec-ad](https://huggingface.co/datasets/foersben/mvtec-ad)，revision c75b39616f84db43677bcc8228caaafaf5096d7f。授權 CC BY-NC-SA 4.0。交付包未包含原始影像及 masks。
