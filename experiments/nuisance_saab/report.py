from run import *
import os
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
font=os.environ.get('CJK_FONT',str(Path.home()/'Library/Fonts/cwTeXQHei-Bold.ttf'))
pdfmetrics.registerFont(TTFont('TW',font));c=Canvas(str(HERE/'Nuisance_Saab_Report.pdf'),pagesize=(595,842))
c.setTitle('多尺度 Saab 正常擾動校準與 PCB 瑕疵定位')
metrics=read(R/'metrics.csv')
def get(n,op,role='test'):return next(r for r in metrics if (r['method'],r['op'],r['role'])==(n,op,role))
def text(x,y,s,size=12,color='#18343B'):
    c.setFillColor(color);c.setFont('TW',size);c.drawString(x,y,str(s))
def body(y,s):
    p=Paragraph(s,ParagraphStyle('body',fontName='TW',fontSize=12,leading=19,wordWrap='CJK',textColor='#18343B'))
    _,h=p.wrap(505,720);p.drawOn(c,45,y-h);return y-h-12
def title(n,s):
    text(45,794,'科技輔助研究方法     /     DeepPCB 歷史評估     /     '+n,11,'#087871');text(45,748,s,22)
def table(y,headers,rows,widths):
    xs=np.r_[45,45+np.cumsum(widths)];c.setFillColor('#DCEFE9');c.rect(40,y-7,514,25,fill=1,stroke=0)
    for x,s in zip(xs,headers):text(x,y,s,10)
    for row in rows:
        y-=23
        for x,s in zip(xs,row):text(x,y,s,10)
    return y-28
title('01','正常波動大的方向，降權後更能看到瑕疵嗎？')
y=body(705,'本輪從正常模板估計各特徵方向平常會波動多少，再降低波動較大方向的權重。這個做法只有在瑕疵訊號能避開那些方向時才有利。主檢驗比較使用完全相同恢復器及定位流程的 B3a 與 B2。')
rr=[]
for n,desc in [('B1','11×11 原基準'),('B2','三尺度等權'),('B3a','Saab 對角校準'),('B3b','Saab 收縮協方差'),('B3c','Saab 穩健校準'),('B5a','像素對角校準'),('B5b','像素收縮協方差'),('B5c','像素穩健校準')]:
    a,b=get(n,'locked'),get(n,'froc05')
    rr.append([n+' '+desc,a['hits'],f"{float(a['fp_image']):.3f}",f"{float(a['precision']):.1%}",b['hits'],f"{float(b['fp_image']):.3f}"])
y=table(y-12,['方法','鎖定命中','誤報/圖','精確率','曲線命中','誤報/圖'],rr,[151,67,63,67,69])
y=body(y,'分母是 74 張歷史圖中的 464 個標註框。鎖定欄使用 40 張驗證圖選出的門檻。曲線欄使用歷史集本身的標註，取每圖最多 0.5 個未配對警報時可命中的最多框數，適合比較排序。兩欄代表不同問題。')
body(y,'研究決策：保留三尺度等權作探索基準。主方法在兩個驗證來源均退步，故 B4 對比排序未啟動。建議以定位與校準的實證分析作為 Mini-Thesis。')
c.showPage();title('02','實驗比較了哪幾件事？')
y=700
for s in ['資料：5 個來源群、70 張正常模板提供 5,320 個訓練區塊。輸入含人工正常擾動及合成局部變化，恢復目標是原乾淨模板。2 個驗證群的 40 張模板另產生 1,120 個正常擾動區塊，估計殘差統計；其 40 張配對待測圖、221 框用於選門檻。其餘 4 個群、74 張待測圖已有歷史探索。','資料稽核：依原始 manifest 核對 ID、來源群及影像雜湊。資料夾是來源代理；沒有實體板序號可以證明所有相似版型均相互獨立。官方說明部分缺陷為人工增補。這批資料沒有獨立正常實體重拍。','B0/B1：完整正交換基配合相同 Ridge、未懲罰截距與相同目標。像素預測殘差與 Saab 殘差逆投影應一致。7、11、13 三尺度重訓並比對舊係數，像素誤差均小於 6×10⁻⁹。','B2：每尺度將有正負號的像素殘差在重疊視窗平均，再取絕對值；除以正常尺度常數後等權相加。常數取正常區塊絕對殘差第 95 百分位，下限 1。另跑單尺度及最大值融合。','B3：先在通道扣正常中心，再以正常標準差、收縮協方差逆平方根，或中位數與分位距進行校準。B5 在像素座標重新估相同統計。完整協方差加等向收縮時，兩個座標的二次型與逆投影等價。對角與分位數模型會因基底而改變。','兩種定位方式：主比較延續逆投影，保留每個視窗內的空間位置。另直接計算各通道校準殘差平方和，以平方平均根把同一分數回填整窗。這一支明確測量只有區塊能量時的定位能力。','配對先以未用標註的地標檢查對位。共識與保留地標改善達標才修正。所有方法共用步長 4、有效區域、每個 11×11 格保留一個峰點。每框至多配一個警報，每警報至多配一框。重複警報會增加誤報。']:
    y=body(y,s)
c.showPage();title('03','低誤報區間的定位結果')
colors=['#007A73','#B24733','#454B98','#777777']
cur=read(R/'froc.csv');x,y,width,height=80,420,430,240
c.setStrokeColor('#999999');c.line(x,y,x+width,y);c.line(x,y,x,y+height)
for v in [0,.25,.5,.75,1]:text(x+v*width-5,y-22,v,9)
for v in [0,.1,.2,.3]:text(x-35,y+v/.35*height,str(v),9)
text(x+130,y-43,'未配對警報數 / 影像',11);text(x-25,y+height+15,'框召回率',11)
for n,col in zip(['B2','B3a','B5a','B1'],colors):
    c.setStrokeColor(col);p=c.beginPath();p.moveTo(x,y);prev=0
    for row in cur:
        if row['method']!=n or row['role']!='test':continue
        f,h=float(row['fp_image']),float(row['recall'])
        if f>1:break
        p.lineTo(x+width*f,y+height*prev/.35);p.lineTo(x+width*f,y+height*h/.35);prev=h
    c.drawPath(p);text(95+95*colors.index(col),352,n,13,col)
y=body(315,'三個尺度各自命中 77、92、94 框。11×11 與 13×13 共同命中 65 框，另各自獨有 27、29 框。三尺度等權達 103 框，最大值融合 93 框。等權相對 11×11 新增 24 框、失去 13 框，淨增 11 框。以 4 個來源群配對重抽並每次重選曲線操作點，召回差 95% 區間為 −2.37 至 +8.82 個百分點。')
body(y,'Saab 對角校準相對等權只新增 5 框、失去 32 框。較小框層（257–1,024 平方像素）從 21/113 降至 13/113。四個歷史群的命中皆下降。該操作點的 precision 為 76%，但召回只有 16.4%。所有歷史框均大於 256 平方像素；真實缺陷像素數未知。')
c.showPage();title('04','哪個環節限制了定位？')
y=700
for s in ['同一批區塊保留空間座標時，B2 在曲線操作點命中 103 框。僅將整窗能量回填後命中 35 框。B3a 相應為 76 與 33 框。能量大小與能量出現在哪一個像素，會導致不同的警報排序。','在共同中心 7×7 範圍內確實有像素被改動的 1,286 個歷史模板合成案例，比較「正常擾動」與「同一擾動再加瑕疵」。B2 的區塊 AUROC 為 0.526，B3a 為 0.530；在測試曲線的 1% FPR 上分別召回 1.01% 與 0.93%。此處 IoU 使用合成遮罩，實際資料只用框匹配。','11×11 正常通道標準差相對兩驗證群合併值的中位比為 1.18 與 0.78；移除最高能量 1% 區塊後為 0.96。群間變化比少數極端值更值得檢查。單靠這個診斷仍無法區分光照、對位、線路內容的因果影響。','下圖取 B3a 鎖定門檻下，分數最高且峰點落在所有 GT 框外的四個局部區域。紅圈是峰點，綠線若出現代表附近框邊。可依圖號及像素座標查原圖。']:
    y=body(y,s)
c.drawImage(str(R/'false_positives.png'),45,y-145,505,147)
body(y-173,'建議優先取得同版型正常重拍，在實際重拍殘差下量測線邊誤報。只有新的來源及固定門檻仍支持校準，才值得擴充模型。')
c.showPage();title('05','逐案證據與計算成本')
rr=[]
for n in ['B1','B2','B3a','B3b','B3c','B5a']:
    v=[r for r in read(R/'cost.csv') if r['method']==n]
    rr.append([n,*[get(n,k)['hits'] for k in ['top1','top3','top5']],f"{1000*np.median([float(r['all_s']) for r in v]):.1f}",f"{int(v[0]['kernel_bytes'])/1024:.1f}"])
y=table(677,['方法','Top-1','Top-3','Top-5','CPU ms/圖','係數 KiB'],rr,[82,73,75,75,95])
for s in ['Top-K 是每張圖送出 K 個警報後，在全部 464 個框裡總共命中幾個。以 B2 為例，Top-5 的 370 個警報有 171 個能一對一配框，所以 precision 為 46.2%。','CPU 為 Apple M6，BLAS 要求單執行緒。表內是 5 張驗證圖各方法端到端 CPU 時間中位數，含讀圖對位。部署時已將線性算子摺合；額外花費主要來自三尺度掃描與重疊還原。逐階段時間和程序高水位見 cost.csv、timing.csv；高水位包含 Python 與工作陣列。','完整逐案表可查每次命中的標註框索引、鎖定門檻警報座標及漏檢。bootstrap.csv 含成對來源群與影像信賴區間；strata.csv 列各類型、面積及來源群；normalization.csv、channels.csv 與模型檔可重建校準。','建議題目：多尺度正常恢復殘差在 PCB 瑕疵定位中的尺度互補與校準限制。若取得新的正常重拍與獨立板型，可重新檢驗正常殘差尺度能否跨群轉移。']:
    y=body(y,s)
c.save()
