# 重現補充的尺度實驗

把 scale_overlap.py 放在第二輪程式附件的 recheck.py 旁。依第二輪附件 README 取得原版本資料後，在解壓目錄執行：

    PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -W error scale_overlap.py source_bundle/prior results scale_new

第一個參數是先前資料和清單目錄，第二個是已完成的第二輪 results，第三個是新輸出目錄。舊 3、5、7 尺度使用 results/candidates.csv，程式驗證重建的命中數與既有摘要相同。新 9、11、13 尺度從資料重跑。label_matches.csv 的 id 與 index 是樣本 ID 和標註框的零起算位置。每個方法欄為同一個標註框是否被其前五候選命中。box_ 開頭是固定 40×40 框的獨立判定。輸出表內的描述性測試負擔結果與驗證鎖定結果分開紀錄。這裡不包含原始資料。
