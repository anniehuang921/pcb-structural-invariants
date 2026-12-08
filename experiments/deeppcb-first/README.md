# DeepPCB H 矩陣實驗重現附件

本次固定使用官方版本 `08e98c4db5922613fb97176eb3d6497d48260cb1` 的 412 個來源檔。抽樣名單為 `sample.json`，雜湊在 `source_git_blob_sha1.txt`。官方 trainval 與 test 名單隨附。壓縮檔內含實驗輸出，原始影像由下載程式取得。

## 執行順序

在解壓縮後的本目錄，以 Python 3.9–3.12 建立虛擬環境並執行。兩次實驗皆需要 NumPy、SciPy、Pillow。CPU 時間會隨機器改變。

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch_data.py
python -W error experiment.py
python -W error exploratory_registration.py
```

下載程式可重跑，已存在且雜湊符合的來源檔會直接保留。也可將同版本官方資料放到 `data/PCBData/` 後再執行驗證。門檻、樣本與輸出涵蓋這批抽樣。主實驗後的重對位與高負擔壓測另存於獨立輸出目錄。

| 檔案或目錄 | 用途 |
| --- | --- |
| `results_final/summary.json` | 主要結果、壓測、耗時、樣本審核 |
| `results_final/frozen_config.json` | 驗證選定的門檻與種子 |
| `results_final/alignment_landmarks.csv` | 105 個地標及其位移 |
| `results_final/operators.json` | 每法每列權重、尺度、特徵值與檢查值 |
| `results_final/mechanism.csv` | 每個受控案例和規則的瑕疵與位移反應 |
| `results_final/*_curves.csv` | 門檻掃描、召回、未配對候選數 |
| `results_final/*_per_image.csv` | 鎖定門檻的逐圖結果 |
| `results_registration/` | 重對位的逐圖位移、比對、門檻與探索壓測 |
| `analysis_decision.md` | 原定 tiny 分母缺失後的判讀與補測 |
| `final_run.log`、`registration.log` | 兩次執行輸出 |

`small` 表示 ≤256 px²，`medium` 表示 257–1024 px²。小框分母為零時召回留空。曲線欄位 `fp` 計的是未與標註框配對的候選，純位移對照另有計數。主試驗 ROI 內縮 3 px；重對位前後的對照皆內縮 11 px；位移壓測皆內縮 8 px。主要 IoU 條件 >0.33，鎖定點另驗證 ≥0.50。
