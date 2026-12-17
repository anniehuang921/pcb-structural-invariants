from core import *
from collections import Counter
from stage1 import names
from stage2 import nn
from overlap import on
allrows=read(R/'all.csv');fields={(r['method'],r['op']):r for r in allrows}
cpu={r['method']:r for r in read(R/'cpu.csv')}
methods=names+nn+on
p=lambda v:'—' if not v else f'{100*float(v):.2f}%'
s=['''# CPU-only PCB 瑕疵定位｜RC2 實驗報告

2026-12-14。依主問題比較讀取位置、重疊步長、多尺度與聚合方式。使用固定的歷史保留集 234 對、1,467 個框。每個操作點由所有圖共同計算。每圖只要多報一點而未配到框，就計一個 FP。無警報時 Precision 不定義。

## 先看一張圖

見 PCB_real_example.png。ID 90100019，第一個 Open，框 [333,366) × [186,223)。橘框含 9 個固定格心，但最高只有 0.093717。全圖點 (353,200) 的分數為 0.833779。用主版正常門檻 0.707767 同線說明會一漏一中。副表獨立曲線門檻 0.540094 時格心仍漏。這是刻意挑選來解釋機制的案例，整體證據請看下表。

方法代號：A0 直接差、A0m 中位；A1 像素與 A2 全 Saab 為 11² 線性正常恢復；S7、S11、S13 為各尺度校準後的原位殘差；A3 等權空間殘差，A4 等權視窗 RMS，raw 表示不做 P95；A5 為局部 SSIM。O 數字為 11² 用不同步長；Abs、RMS 皆在步長 4 對同一像素跨視窗聚合，與 A4 的整個視窗先壓成單值不同。所有主方法與步長比較均採相同有效區、半徑與配對，grid 只作稀疏診斷。
''']
for op,title in [('normal','正常模板鎖定後的歷史評估'),('valGT','使用真實驗證框鎖定後的歷史評估'),('curve','保留集曲線診斷 ≤0.5 FP/圖，僅比較排序')]:
 s.extend(['## '+title,'','|方法|命中|召回率|警報|精確率|誤報|FP/圖|','|---|---:|---:|---:|---:|---:|---:|'])
 for m in methods+['A2_grid']:
    if (m,op) not in fields:continue
    q=fields[m,op];s.append(f"|{m}|{q['tp']}|{p(q['recall'])}|{q['preds']}|{p(q['precision'])}|{q['fp']}|{float(q['fpi']):.4f}|")
 s.append('')
s+=['## Top-K 與單機成本','','每欄 Top-K 為每圖取前 K 個點後的總命中框數。獨立單程序 24 張的總時間包含讀檔與雜湊，5 張暖機。模型大小不含執行時工作區。','', '|方法|Top1|Top3|Top5|P50 ms|P95 ms|峰值 MiB|模型 bytes|','|---|---:|---:|---:|---:|---:|---:|---:|']
for m in methods:
 a=[fields[m,'top'+str(k)]['tp'] for k in (1,3,5)]
 c=cpu.get(m);v=[f"{float(c[k]):.1f}"for k in ('p50_ms','p95_ms','peak_MiB')]+[c['model_files_bytes']] if c else ['—']*4
 s.append('|'+ '|'.join([m]+a+v)+'|')
s+=['','raw 與 Abs/RMS 為共享計算消融，未分別量獨立峰值。各種步長運算有不同實作，O1 是內區精確對應的卷積 FFT，直接法交叉檢查最大差見 overlap.log。','','## 配對比較','','括號為 5,000 次重抽的 95% 區間，單位為百分點。曲線每次重新找預算內操作點。只含三群，群組區間很離散。','','|曲線比較|召回差|按圖重抽|按群重抽|','|---|---:|---:|---:|']
ci=read(R/'bootstrap.csv')
for z in ci:
 if z['op']!='curve' or z['unit']!='image':continue
 a,b=z['a'],z['b'];v=next(t for t in ci if t['unit']=='group' and (t['a'],t['b'],t['op'])==(a,b,'curve'))
 f=lambda u:f"{float(u['low'])*100:.2f} 到 {float(u['high'])*100:.2f}"
 diff=float(fields[a,'curve']['recall'])-float(fields[b,'curve']['recall'])
 s.append(f'|{a} − {b}|{diff*100:+.2f}|{f(z)}|{f(v)}|')
s+=['','## 正常鎖定後的漏框原因','','below 為框內最高分低於門檻，suppressed 為框內有達標點但 NMS 後消失，competing 為保留點配給其他框。此分法不能把模型反應弱與門檻過嚴完全分開。','','|方法|命中|低於門檻|被抑制|配對競爭|','|---|---:|---:|---:|---:|']
for job in ['s1','s2']:
 r=read(R/(job+'_failure.csv'))
 for m in sorted({q['method'] for q in r}):
    c=Counter(z['reason'] for z in r if z['method']==m);assert sum(c.values())==1467 and c['hit']==int(fields[m,'normal']['tp'])
    s.append('|'+m+'|'+'|'.join(str(c[k]) for k in ['hit','below','suppressed','competing'])+'|')
Path('REPORT.md').write_text('\n'.join(s)+'\n')
with open('REPORT.md','a') as f:f.write(Path('findings.md').read_text())
