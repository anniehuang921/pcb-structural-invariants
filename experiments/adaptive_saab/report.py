from baseline import *
import os
from PIL import Image,ImageDraw
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader
pdfmetrics.registerFont(TTFont('zh',os.environ.get('CJK_FONT',str(Path.home()/'Library/Fonts/cwTeXQHei-Bold.ttf'))))
c=Canvas(str(D/'Adaptive_Saab_Report.pdf'),pagesize=(760,535))
c.setTitle('非線性與結構自適應 Saab 正常恢復')
def text(x,y,s,n=13,color='#213944'):
    c.setFont('zh',n);c.setFillColor(color);c.drawString(x,y,str(s))
def header(n,title):
    text(34,502,'科技輔助研究方法     /     Mini-Thesis                                        DeepPCB    '+str(n),10,'#167366')
    text(34,456,title,23)
def table(y,head,rows,width,step=22):
    for i,row in enumerate([head]+rows):
        x=36
        for v,w in zip(row,width):text(x,y,v,12,'#157467' if i==0 else '#223845');x+=w
        y-=step
rd=lambda n:read(R/(n+'.csv'));metrics=rd('metrics')
get=lambda n,o:next(r for r in metrics if (r['method'],r['op'])==(n,o))
methods=['M0','M1a','M1b','M1c','M2a','M2b','M2c','multi_globalbase']
labels=['全域線性','共用折點','逐通道折點','瑕疵引導增強','兩類結構','四類結構','三尺度四類','三尺度全域']
header(1,'單尺度非線性與結構分區都降低了低誤報召回')
table(402,['方法','驗證鎖定命中','驗證鎖定 FP／圖','測試 FROC 命中','FROC 精確率'],[[lab,a['hits'],f"{float(a['fp_image']):.2f}",b['hits'],f"{float(b['precision']):.1%}"] for n,lab in zip(methods,labels) for a,b in [(get(n,'locked'),get(n,'froc05'))]],[164,132,150,140,100],23)
text(36,155,'四十張驗證圖選門檻，七十四張歷史圖評估；兩批各有 221、464 個標註框。')
text(36,116,'右兩欄是從測試 FROC 回看每圖至多 0.5 個誤報的結果。同分整批納入。')
text(36,78,'三尺度全域的增益尚未通過獨立來源驗證。建議以正常恢復的受控比較為論文主張。')
c.showPage();header(2,'三種模型實際看到什麼？')
for i,(k,v) in enumerate([('M0　全域線性','待測圖塊變成 Saab 特徵，用一套 Ridge 預測乾淨模板。'),('M1　通道非線性','只有超出正常範圍的通道才額外放大，再用重新訓練的 Ridge 預測乾淨特徵。'),('M2　模板分區','由正常模板決定用哪套 Ridge。三尺度均在同一中心打分，再合併異常圖。')]):
    text(36,398-87*i,k,16,'#197366');text(36,368-87*i,v)
text(36,128,'模型訓練只用 70 個正常模板衍生的 5,320 個圖塊。所有方法共用乾淨目標、對位和候選位置。')
text(36,96,'M0 在每張圖逐格重現舊分數及峰點，找回同一批 92 框。零增強、單一閘門均通過等價檢查。')
text(36,64,'完整特徵維度為 49、121、169。角點訓練案例在 11 尺度只有 191 筆，低於 242 門檻，回退全域。')
c.showPage();header(3,'非線性改變了排序，但沒有幫助最前面的警報')
syn={r['method']:r for r in rd('synthetic') if r['group']=='all'}
table(403,['方法','合成 AUROC','合成 AP','真實排序相關','實圖 Top-1/3/5 命中'],[[n,f"{float(syn[n]['auc']):.3f}",f"{float(syn[n]['ap']):.3f}",f"{float(get(n,'locked')['rank_rho']):.3f}",' / '.join(get(n,'top'+str(k))['hits'] for k in (1,3,5))] for n in ['M0','M1a','M1b','M1c','linear_gain','scale','pixNL']],[144,112,102,124,180])
text(36,192,'每個合成瑕疵和同位置正常擾動成對，共 1,286 對。AP 的隨機水準為 0.5。')
text(36,155,'M1c 有約 6.6% 通道值被改變；整體排序與 M0 很接近，但低誤報下多漏掉 57 個原命中框。')
text(36,120,'同時新增 2 框。單純線性增益控制為 93 框；相同規則在像素中未觸發增強，回到 92 框。')
text(36,81,'低對比生成不一定真的斷線。真實改動 mask、按型別的合成結果與拓撲確認案例另見資料包。')
c.showPage();header(4,'分區是否學到幾何？與等容量控制比較')
control=['M0','M2a','M2b','M2_pixel','M2_shuf','M2_intensity','M2c','multi_pixelsbase','multi_globalbase','multi_max','multi_agree']
table(411,['方法','固定預算命中','精確率','每圖誤報','鎖定門檻命中'],[[n,b['hits'],f"{float(b['precision']):.1%}",f"{float(b['fp_image']):.2f}",get(n,'locked')['hits']] for n in control for b in [get(n,'froc05')]],[205,130,110,124,100],21)
text(36,128,'M2_pixel 是同分區、獨立訓練的像素 Ridge。M2_shuf 是與類別數量匹配的偽隨機分派。')
text(36,98,'單尺度結構與像素模型皆為 3 框，多尺度皆為 2 框。幾何分區落後以平均亮度分群的控制。')
text(36,64,'交集是校準後取最低分；最大分、等權平均與最低分均保留完整曲線。')
c.showPage();header(5,'FROC 與來源群不確定性')
cur=rd('froc');x,y,w,h=62,211,416,181
c.setStrokeColor('#adbfba');c.rect(x,y,w,h)
for k,(n,col) in enumerate([('M0','#147565'),('M1c','#b2842a'),('M2c','#c64d4b'),('multi_globalbase','#454996')]):
    p=c.beginPath();p.moveTo(x,y)
    for r in cur:
        if r['method']!=n:continue
        a=float(r['fp_image']);b=float(r['recall'])
        if a>5:break
        p.lineTo(x+w*a/5,y+h*b)
    c.setStrokeColor(col);c.drawPath(p);text(498,367-30*k,n,13,col)
text(40,y-4,'0');text(40,y+h-4,'1');text(x+w-8,y-19,'5');text(132,168,'橫軸：每張圖的誤報數　縱軸：框召回率',12)
ci=rd('reestimated_froc_ci')
for j,n in enumerate(['M1c','M2c','multi_globalbase']):
    a=next(r for r in ci if r['method']==n and r['unit']=='group')
    text(36,126-25*j,f"{n} 對 M0，重新取 FROC 操作點的來源群 95% 區間：{100*float(a['lo']):+.1f} 至 {100*float(a['hi']):+.1f} 個百分點。",12)
text(36,35,'四個群不足以建立外部泛化保證。逐影像重抽、來源分層與固定門檻的區間另外提供。',11)
c.showPage();header(6,'為什麼受控實驗能分開，實圖卻大量誤報？')
text(36,398,'相同能量平移與缺料，72 個已知位置的二值直線配置（平手半勝）。')
ee=rd('equal_energy')
table(350,['檢查','缺料相對於平移的配對勝率','實圖固定預算命中'],[[lab,f"{np.mean([float(r['win']) for r in ee if r['method']==n]):.1%}",get(m,'froc05')['hits']] for n,m,lab in [('globalbase','M0','全域線性'),('M1c','M1c','合成引導非線性'),('fourbase','M2b','四類正常結構')]],[200,240,170])
text(36,222,'邊緣類的 M2b 對合成瑕疵所保留的信號比例約 43%，高於 M0 的 19%。但它在正常擾動')
text(36,195,'上的殘差 RMS 同時從 22.3 升至 47.5 灰階。放大瑕疵反應並不保證警報更可靠。')
text(36,156,'M2c 的鎖定框外警報 331 個，其中 239 個落在邊緣代理類，196 個來自同一來源群。')
text(36,118,'僅 6/74 張接受重新對位，所有測試圖的地標剩餘位移 P90 都超過 1 px。沒有低殘差對照組，')
text(36,90,'無法歸因給對位。暗背景／亮線是假設；模板類別也沒有人工拓撲真值。')
c.showPage();header(7,'實際板圖中的漏檢與誤報')
fail=rd('failure_cases');ctx=rd('cases')
for j,kind in enumerate(('missed_box','outside_GT')):
    candidates=[a for a in fail if a['method']=='M2c' and a['kind']==kind]
    if kind=='missed_box':
        found={(a['id'],s) for a in ctx if a['op']=='locked' and a['method']=='M0' for s in a['matched'].split()}
        candidates=[a for a in candidates if (a['id'],a['index']) in found]
    ex=sorted(candidates,key=lambda a:(a['id'],int(a['index'])))[0];row=next(a for a in manifest if a['id']==ex['id']);cx,cy=float(ex['x']),float(ex['y']);left=int(np.clip(cx-45,0,550));top=int(np.clip(cy-45,0,550))
    ref=image(row,'template');obs=image(row,'image');_,vs=registration(ref,obs);g=vs['subpixel'][1]
    for k,im in enumerate((ref,obs)):
        tile=Image.fromarray(im).convert('RGB');d=ImageDraw.Draw(tile);dx=g['dx'] if not k else 0;dy=g['dy'] if not k else 0
        for X,Y,Z,T,_ in boxes(row):d.rectangle((X-dx,Y-dy,Z-dx,T-dy),outline='#29cd7c',width=1)
        if kind=='outside_GT':d.ellipse((cx-dx-3,cy-dy-3,cx-dx+3,cy-dy+3),fill='#fb432d')
        a=tile.crop((left-dx,top-dy,left+90-dx,top+90-dy)).resize((142,142),Image.Resampling.NEAREST)
        c.drawImage(ImageReader(a),36+161*k,245-180*j,142,142)
    text(376,342-180*j,('M0 命中，M2c 漏掉' if j==0 else 'M2c 在標註框外報警'),16);text(376,302-180*j,'影像 '+row['id']+'　索引 '+ex['index'],12)
text(36,414,'左：正常模板　右：待測圖　綠框：GT　紅點：警報',12)
text(36,32,'案例按 ID 與索引排序取第一例。完整逐案索引、座標和分數見 failure_cases.csv。',11)
c.showPage();header(8,'CPU 成本與下一步')
bench=rd('bench')
table(414,['模型','權重 KiB','每圖中位 ms','記憶體 MiB','對位 ms','圖塊提取 ms'],[[a['method'],f"{int(a['weight_bytes'])/1024:.1f}",f"{float(a['inference_ms']):.1f}",f"{float(a['peak_rss_MiB']):.1f}",f"{float(a['reg_ms']):.1f}",f"{float(a['extract_ms']):.1f}"] for a in bench],[139,114,131,119,89,110],22)
text(36,161,'Apple M6，單執行緒 BLAS，獨立行程各 10 張，I/O 另列。各線性模型已精確摺合。')
text(36,127,'主要尺度較小框 257–1024 px² 有 113 個：M0 命中 17 個，M1c 命中 8 個，M2c 命中 1 個。')
text(36,94,'≤256 px² 沒有真實框，微小像素瑕疵只能以合成 mask 論證。')
text(36,56,'保留全域正常恢復，將多尺度全域平均列為待獨立確認。停止擴增本版非線性與硬分區模型。')
c.showPage();c.save()
