from common import *
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
pdfmetrics.registerFont(TTFont('TW',os.getenv('CJK_FONT',str(Path.home()/'Library/Fonts/cwTeXQHei-Bold.ttf'))))
c=Canvas(str(D/'Supervised_Saab_Report.pdf'),pagesize=(595,842));c.setTitle('弱框監督的 PCB 配對特徵差分定位')
lock=json.loads((R/'locked.json').read_text());win=lock['winner'];sel=lock['family'];pix='pixel'+win[4:];dct='dct'+win[4:]
metrics=read(R/'test_metrics.csv');val=read(R/'validation_metrics.csv')
def metric(n,op,src=metrics):return next(r for r in src if r['method']==n and r['op']==op)
methods={'正常恢復，共用候選':'S0_common','正常恢復，原生峰點':'S0_native','13×13 像素平均絕對差':'raw_abs','邏輯迴歸，7×7 Saab':sel['S1'],'多實例，平滑最大值':sel['S3'],'小型 MLP，Saab':win,'相同 MLP，像素':pix,'相同 MLP，DCT':dct}
def txt(x,y,s,size=11,color='#18343b'):
    c.setFont('TW',size);c.setFillColor(color);c.drawString(x,y,str(s))
def title(n,h):
    txt(42,794,'科技輔助研究方法    /    Mini-Thesis 可行性實驗    /    '+n,11,'#087871');txt(42,746,h,22)
def para(y,s):
    p=Paragraph(s,ParagraphStyle('b',fontName='TW',fontSize=12,leading=19,wordWrap='CJK',textColor='#18343b'));_,h=p.wrap(508,780);p.drawOn(c,42,y-h);return y-h-13
def table(y,head,rr,widths):
    xs=np.r_[42,42+np.cumsum(widths)]
    c.setFillColor('#deefec');c.rect(37,y-6,518,21,fill=1,stroke=0)
    for i,s in enumerate(head):txt(xs[i],y,s,10)
    for row in rr:
        y-=23
        for i,s in enumerate(row):txt(xs[i],y,s,10)
    return y-25
title('01','框標註讓配對差分更有用，Saab 的獨有增益待證')
y=para(706,'在 234 對保留影像的 1,467 個瑕疵框中，每圖 0.5 個誤報的曲線操作點，小型 Saab 分類器命中 665 框。無監督恢復使用原生峰點命中 360 框，換成與分類器共用的候選位置只命中 76 框。保留較強的原生基準，能避免誇大監督方法的改善。')
rows=[]
for label,n in methods.items():
    a,b,d=map(lambda o:metric(n,o),['locked05','curve05','curve10'])
    rows.append([label,a['hits'],f"{float(a['fp_image']):.3f}",f"{float(a['precision']):.1%}",b['hits'],d['hits']])
y=table(y-5,['方法','鎖定命中','FP/圖','Precision','曲線 0.5','曲線 1.0'],rows,[154,62,60,68,68])
y=para(y,'鎖定欄以 227 對驗證圖選出的門檻直接套用。Saab MLP 送出 799 個警報，678 個成功配框，另 121 個未配對，平均 0.517 FP/圖，略超原定預算。曲線欄在測試集內重新找操作點，只用於比較排序。')
para(y,'研究決策：保留輕量監督式配對差分。三種表示都能使用同一個分類器；目前的資料無法支持 Saab 在相同誤報預算下穩定勝過 DCT 或像素。')
c.showPage();title('02','一對影像如何成為訓練資料？')
y=700
for s in ['一對是同一線路區域的正常模板與待測影像，另附一個含多個框的標註檔。盤點完整 1,500 對，固定 5 個群訓練、2 群驗證、4 群候選保留。排除 98 個以前使用過的保留群 ID，並排除 3 個跨集近重複開發樣本。group12000 的 14 對全部已用過，故實際保留集來自 3 群。','最終訓練 938 對／6,697 框，驗證 227 對／1,218 框，保留 234 對／1,467 框。所有保留 ID 及模板、待測圖完整像素雜湊均未在舊 manifest 使用過。來源群早已參與過歷史研究，因此無法推論跨新板廠或新產品的泛化。','每張圖沿用不讀標註的條件式次像素對位。對位後在每個 11×11 格內找出 3×3 區域黑白相位差最多的位置，若同分取靠近格心者。全圖每次計算 3,136 個候選。三種表示、分類器及共用候選的恢復器均看相同位置。','訓練時每框至多選一個高差異可靠性代理點。6,697 框中有 6,696 框符合條件。擴框外的平坦背景、線內、邊緣和差異很大的難負例，提供正常參照。MIL 則告訴模型「這一袋中應至少有一處異常」；袋子最多 8 點，保持同樣大小的對照負袋。推論時不知道框在哪裡。','保留集框內未發生黑白相位改變的像素比例中位數是 89.7%。相位不變可能是未變線路、背景或未跨過灰階門檻的變化；相位改變也可能源於錯位。實際缺陷遮罩及背景占比沒有真值。']:
    y=para(y,s)
c.showPage();title('03','換基底、多尺度與分類器各自做了什麼？')
y=700
for s in ['令 d 為待測 patch 減同座標模板 patch 的像素向量。各尺度投影為 Uₛ Cₛ d，其中 Cₛ 裁切中心、Uₛ 為正交 Saab 或 DCT，像素對照使用單位矩陣。完整維度為 49、121、169，多尺度共 339 維。保留正負號再串接絕對值共 678 維。用訓練資料估計各尺度一個 RMS。','只使用 signed 差分時，線性分類的權重能經 Uₛ 轉置還原到像素基底。以 1,000 個實例檢查，換基後 logit 最大差小於 0.000001。13×13 已包含內部兩個尺度的像素；串接改變權重與正則化。先取通道絕對值或加入 ReLU 時，分類器才會在這些表示下呈現不同歸納偏好。','S1 使用帶 L2 懲罰的邏輯迴歸，正負類等權。S2 使用單層 64 個 ReLU、均衡抽樣與兩個權重衰減值。S3 使用線性實例分數，對袋作最大值或 log-mean-exp 聚合。選模使用驗證框定位召回。訓練用 logit 或 sigmoid 不改變警報排序。']:
    y=para(y,s)
ex=read(R/'exploratory_validation_only.csv')
y=table(y-5,['驗證 MLP 尺度','7','11','13','7+11','11+13','三尺度'],[['0.5 FP/圖命中',*[r['validation_hits05'] for r in ex[:6]]]], [118,53,52,53,57,65])
y=para(y,'MLP 的 11×11 單尺度為 529 框，三尺度 538 框。參數數量也從 15,617 增到 43,521。每尺度保留 16 個方向的探索性驗證，Saab 為 491、DCT 為 537、等距取像素為 504，分母皆 1,218。這些補充比較未用於重選模型或開啟第二次保留評估。')
para(y,'同抽樣方式的 Saab MLP 訓練／驗證弱正例 AP 為 0.992／0.992；保留集完整候選按「峰點落框」計算 AP 僅 0.448。兩者的正例定義和盛行率不同，顯示容易分類的訓練樣本不能代替全圖定位評估。')
c.showPage();title('04','在相同誤報預算下比較排序')
curves=read(R/'test_froc_pr.csv');cols=['#00766c','#c04c39','#4c54a4','#575757']
def plot(y,ispr):
    x=85;w=440;h=172;c.setStrokeColor('#666666');c.line(x,y,x+w,y);c.line(x,y,x,y+h)
    for j in range(5):txt(x-30,y+h*j/4,'%.2f'%(j/4),8)
    for j in range(5):txt(x+j*w/4,y-15,'%.2f'%((1 if ispr else 2)*j/4),8)
    txt(x,y+h+8,'Precision' if ispr else 'GT 框召回率',10);txt(x+160,y-32,'GT 框召回率' if ispr else '平均未配對警報 / 圖',10)
    for n,col in zip([win,dct,pix,'S0_native'],cols):
        pts=[(float(r['recall'] if ispr else r['fp_image'])/(1 if ispr else 2),float(r['precision'] if ispr else r['recall'])) for r in curves if r['method']==n]
        p=c.beginPath();p.moveTo(x,y+(h if ispr else 0));c.setStrokeColor(col)
        for a,b in pts:
            if a>1:break
            p.lineTo(x+a*w,y+b*h)
        c.drawPath(p)
plot(473,False);plot(210,True)
for i,(s,col) in enumerate(zip(['Saab MLP','DCT MLP','像素 MLP','原生正常恢復'],cols)):txt(55+i*130,146,s,11,col)
para(119,'圖上每一點對應一個門檻。PR 圖限於原始紀錄的 0–5 FP/圖範圍。Saab 對 DCT 的 0.5 FP/圖召回只多 13 框，群組配對重抽的 95% 差值區間為 −1.13 至 +3.04 個百分點。')
c.showPage();title('05','哪些瑕疵抓得到？漏在哪裡？')
counts=[('開路',182,304),('短路',81,210),('缺口',142,273),('毛刺',81,213),('多銅',81,230),('針孔',98,237)]
y=table(692,['瑕疵類型','命中／總框','Saab MLP 曲線召回'],[[l,f'{a}/{b}',f'{a/b:.1%}'] for l,a,b in counts],[150,160])
y=para(y,'0.5 FP/圖時，在 257–1,024 平方像素的小框層命中 242/495。所有 1,467 個框都包含可一對一配對的候選。仍有 802 框未命中，顯示低誤報下的排序比「框內有沒有任何候選」更限制召回。框內有候選並不能證明點落在實際缺陷像素。')
c.drawImage(str(R/'failure_examples.png'),96,133,width=397,height=302)
para(118,'鎖定門檻案例。上排紅圈為框外警報，下排為漏檢；綠框是官方標註。逐圖索引見 test_cases.csv，原圖座標可查 test_failures.csv。')
c.showPage();title('06','研究判斷與文獻定位')
y=700
for s in ['數學：signed 線性分類的假設空間等價。加入通道絕對值與小型非線性模型後可重新排序；配對控制尚無法證明 Saab 對相同容量的像素／DCT 模型有穩定收益。','工業：驗證鎖定的 MLP 門檻稍微超出 0.5 誤報預算。三種完整表示的 MLP 皆約 16 ms/圖（CPU 中位數，含讀圖對位）。主分類器權重檔約 171 KiB，另需投影基底。整批推論程序峰值約 167 MiB。10/234 圖接受對位修正，局部地標殘餘 p90 的逐圖中位數約 3.22 px；沒有受控重拍可把誤報原因歸於單一項。','視覺：本輪三個來源群上，小型 MLP 相對原生正常恢復的成對召回差為 +20.8 個百分點，來源群 95% 區間 +16.2 至 +27.1 個百分點。資料使用方式、模板輸入與模型一起改變，不能把全部增益歸因於標籤或 Saab。','審稿：建議補充題目為「弱框監督下 PCB 配對差分的輕量定位：像素、DCT 與 Saab 的受控比較」。可交付的貢獻為共用候選、原生峰對照、正交換基檢核與群組切分評估。保留群僅三組；使用同資料集、同影像製程；類別只用於分層，沒有學習六類偵測。','文獻：DeepPCB 原始配對監督偵測報 98.6% mAP；U²D²PCB 以正常圖與合成缺陷訓練報 95.78% mAP；EEDD 在轉換後 DeepPCB-A 報 SURF + Energy 單類 F1 92.3%；YOLO-BFRV 單圖偵測報 DeepPCB mAP 98.6%。本輪是類別無關的點對框 FROC。相關監督方式、切分可核實程度與來源逐項列於 related_work.md。']:
    y=para(y,s)
c.save()
rows=read(D/'split_manifest.csv');groups=[]
for g,role in sorted(set((r['group'],r['role']) for r in rows)):
    subset=[r for r in rows if (r['group'],r['role'])==(g,role)];groups.append(dict(group=g,role=role,images=len(subset),**{'class'+str(i):sum(int(r['class'+str(i)]) for r in subset) for i in range(1,7)}))
write(R/'group_type_counts.csv',groups);write(R/'representation_controls.csv',[r for r in metrics if r['method'] in [win,dct,pix]])
