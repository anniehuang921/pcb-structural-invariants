# 文獻比較

| 研究 | 訓練監督與 GT 用途 | 資料與切分 | 推論時模板 | 原文指標與值 | 可直接和本輪比較？ |
|---|---|---|---|---|---|
| DeepPCB / Tang、He 等，Online PCB Defect Detector | 監督式框與類別，另探半監督 | 1,500 對，官方 1,000 訓練、500 測試 | 有，輸入配對 | 98.6% mAP；官方評估類別相符且框 IoU >0.33 | 否，切分、預測形式與指標不同 |
| U²D²PCB，IEEE TIM 2024 | 正常圖加人工缺陷訓練重建與判別網路；真實標註作評估 | DeepPCB；公開摘要未核實實際 ID 或張數切分 | 判別器輸入待測圖與重建圖，未要求成對模板 | DeepPCB 95.78% mAP | 否，監督、輸入及評估不同 |
| EEDD，Electronics 2023 | 傳統邊緣對位與能量偵測；轉換後 GT 作評估 | 官方 500 張測試圖施加幾何擾動、裁成 512×512，稱 DeepPCB-A | 有 | SURF + Energy 的單類 F1 92.3%，同對位 + XOR 為 85.5% | 否，影像、框 IoU 與單點操作條件不同 |
| YOLO-BFRV，Sensors 2024 | 監督式單圖物件偵測，框與類別 | 另在 DeepPCB 1,500 張評估；該段未提供可重建的切分 ID | 單圖偵測，未報成對模板輸入 | DeepPCB mAP 98.6%（圖 8） | 否，無相同切分與框匹配 |
| 本實驗 | 以訓練框選弱正例或袋，測試框只評估 | 938/227/234 對，另排除 101 對 | 有 | 類別無關的點對框 FROC、鎖定門檻 precision/recall | 只能與同一流程內的控制組比較 |

來源：[DeepPCB 原文](https://arxiv.org/abs/1902.06197)、[官方資料及評估](https://github.com/tangsanli5201/DeepPCB)、[U²D²PCB](https://doi.org/10.1109/TIM.2024.3386210)、[EEDD §4、表 2](https://www.mdpi.com/2079-9292/12/10/2306)、[YOLO-BFRV §3.1.2](https://pmc.ncbi.nlm.nih.gov/articles/PMC11436030/)。
