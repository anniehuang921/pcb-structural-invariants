import os
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader
from data import *
from inference import infer
from evaluation import coordinates
rd=lambda n:list(csv.DictReader((R/(n+'.csv')).open()))
font=os.environ.get('CJK_FONT',str(Path.home()/'Library/Fonts/cwTeXQHei-Bold.ttf'))
pdfmetrics.registerFont(TTFont('zh',font));pdf=Canvas(str(D/'Research_Report.pdf'),pagesize=(740,555))
pdf.setTitle('Saab 特徵增強與正常恢復：DeepPCB 實驗報告')
def txt(x,y,s,size=13,c='#223943'):
    pdf.setFillColor(c);pdf.setFont('zh',size);pdf.drawString(x,y,str(s))
def title(i,text):
    txt(32,520,'科技輔助研究方法    /    Mini-Thesis                                  Saab 特徵恢復     '+str(i),10,'#146e67')
    txt(32,480,text,24)
def table(y,labels,rows,ws,dy=23,sz=12):
    for i,row in enumerate([labels]+rows):
        x=36
        for v,w in zip(row,ws):txt(x,y,v,sz,'#147467' if i==0 else '#223943');x+=w
        y-=dy
def frameplot(x,y,w,h,series,xmax,ymax):
    pdf.setStrokeColor('#a9bab5');pdf.rect(x,y,w,h)
    for pts,col in series:
        p=pdf.beginPath()
        for i,(a,b) in enumerate(pts):
            if a>xmax:break
            (p.lineTo if i else p.moveTo)(x+a*w/xmax,y+b*h/ymax)
        pdf.setStrokeColor(col);pdf.drawPath(p)
    txt(x-13,y-6,'0',9);txt(x+w-8,y-17,str(xmax),9);txt(x-21,y+h-2,str(ymax),9)
def draw_img(im,x,y,w,h):pdf.drawImage(ImageReader(im),x,y,w,h)
def filters(m):
    u=m['U'];tile=65;w=int(np.sqrt(len(u)))
    atlas=Image.new('RGB',(w*tile,w*tile),'white');p=ImageDraw.Draw(atlas)
    for i,k in enumerate(u):
        norm=k.reshape(w,w)/abs(k).max();rgb=np.ones((w,w,3))*253
        for mask,target in [(norm>0,[25,109,146]),(norm<0,[178,59,45])]:
            rgb[mask]+=np.abs(norm[mask,None])*(np.array(target)-253)
        px=i%w*tile;py=i//w*tile
        atlas.paste(Image.fromarray(rgb.astype('uint8')).resize((49,49),Image.Resampling.NEAREST),(px+7,py+3))
        p.text((px+5,py+50),str(i)+(' *' if i in m['sel'] else ''),fill='#182d36')
    atlas.save(V/f'Filters_{w}.png');return atlas
for w in cfg['scales']:
    if w!=11:filters(dict(np.load(R/f'model_{w}.npz')))
m=dict(np.load(R/'model_11.npz'));im=filters(m)
metrics=rd('real_metrics_11');get=lambda n,o:next(t for t in metrics if t['method']==n and t['op']==o)
title(1,'完整正常恢復有效，Saab 座標未帶來額外命中')
txt(36,429,'歷史測試集 74 對真實板圖、464 個瑕疵框。同一 FROC 預算下比較。',15)
rows=[]
for method,label in [('B3_A','像素完整恢復／乾淨目標'),('M1_A','Saab 完整恢復／乾淨目標'),('M1_B','Saab 完整恢復／保留擾動'),('M4','選 30 個 Saab 方向＋恢復'),('M5','選 30 個像素位置＋恢復')]:
    a=get(method,'froc0.5');rows.append([label,a['hits'],f"{float(a['recall']):.1%}",f"{float(a['precision']):.1%}"])
table(375,['方法（11×11）','命中框','召回','警報精確率'],rows,[300,90,100,100])
txt(36,190,'校準與實際誤報有差距。以完整像素恢復為例，鎖定門檻命中 133 框，')
txt(36,166,'平均每張有 1.80 個誤報。上表是沿真實測試曲線、每圖最多 0.5 個誤報的結果。')
txt(36,104,'結論限定於此資料及設置。人工正常擾動不能取代同產品的實體重拍。')
pdf.showPage()
title(2,'一塊影像有四個版本，只有兩個用來提供恢復目標')
arr=np.load(R/'synthetic_test.npz')['images'];meta=rd('synthetic_test')
i=next(i for i,v in enumerate(meta) if int(v['amp'])>=10 and (arr[3,i]!=arr[1,i]).sum()>10 and arr[0,i].std()>30)
for j,(lab,a) in enumerate(zip(['原始 x','正常擾動 n','只有瑕疵','擾動加瑕疵 y','真實改動 mask'],[*arr[:,i],255*(arr[3,i]!=arr[1,i]).astype('uint8')])):
    a=Image.fromarray(a).resize((107,107),Image.Resampling.NEAREST)
    draw_img(a,35+137*j,298,107,107);txt(35+137*j,274,lab,11)
txt(35,224,'完整 Saab 把像素換成正交座標。訓練時輸入 y，目標 A 是 x，目標 B 是 n。')
txt(35,196,'推論時用待測特徵減去預測的正常特徵，將殘差逆投影到各像素，再平均重疊視窗。')
txt(35,156,'若每個方向都保留，平方距離與 Ridge 的懲罰都不因正交換基改變。')
txt(35,128,'11×11 兩套獨立法方程的最大預測差小於 0.000000005 灰階。')
txt(35,86,'70 張正常模板訓練、40 張獨立模板合成校準、74 對歷史實圖測試。')
txt(35,61,'298 份使用過的影像經跨組雜湊與 32×32 黑白縮圖檢查，未發現重複。',11)
pdf.showPage()
title(3,'11×11 的 121 個 Saab 方向')
draw_img(im,33,56,395,395)
txt(448,409,'每格是一個 11×11 濾波器。',13)
txt(448,377,'藍色是正權重，紅色是負權重。',12)
txt(448,345,'各格依自身最大絕對值縮放。',12)
txt(448,313,'0 是全圖塊平均亮度的 DC 方向。',12)
txt(448,281,'星號標示合成辨識比最高的 30 個。',12)
channels=rd('channels_11')
for j,g in enumerate(['point','square7','hole','break']):
    c=max(channels,key=lambda a:float(a[g]));txt(448,226-j*27,f"{g} 的最高比值在方向 {c['channel']}。",12)
txt(36,30,'此編號依本批訓練資料而定。濾波器形狀可以解釋權重，單憑編號不能指認實際瑕疵類別。',10)
pdf.showPage()
title(4,'正常變異與瑕疵敏感度是兩件事')
for j,(key,lab) in enumerate([('eigenvalue','正常通道變異數 log10(1+variance)'),('R','瑕疵能量／正常擾動能量')]):
    vs=[float(c[key]) for c in channels];vs=np.log10(1+np.array(vs)) if j==0 else vs
    frameplot(48+350*j,277,277,130,[(list(enumerate(vs)),'#147467')],120,7 if j==0 else .012)
    txt(48+350*j,426,lab,11)
series=[]
for key,col in [('edge','#ae5736'),('line','#1c7666'),('background','#405d9b')]:
    # Offset removed before comparing spread.
    val=np.array([float(c[key+'_q90'])-float(c[key+'_q10']) for c in channels])
    series.append((list(enumerate(np.log10(1+val))),col))
frameplot(48,64,277,128,series,120,4)
txt(48,211,'正常通道分布寬度 log10(1+Q90−Q10)',11)
txt(398,170,'橘：線路邊緣　綠：線內　藍：背景',12)
txt(398,135,'橫軸是通道編號。邊緣與平坦區的分布不同。',11)
txt(398,99,'最大辨識比僅 0.0116；這批設定下，',12)
txt(398,75,'連排名第一的方向也更受正常擾動影響。',12)
pdf.showPage()
title(5,'微小弱對比改動能否與正常變動分開？')
sm=[r for r in rd('synthetic_metrics') if r['group']=='all'];fx={r['method']:r for r in rd('fixed_fpr') if r['group']=='all'}
table(418,['方法','AUROC','AUPRC','FPR≤1% 召回','平均像素 IoU'],[[r['method'],f"{float(r['auc']):.3f}",f"{float(r['ap']):.3f}",f"{float(fx[r['method']]['recall_at_fpr01']):.1%}",f"{float(r['iou']):.3f}"] for r in sm if r['method'] in ['M4','M5','M3','random','high','low','M2','M1_A','M1_B']],[120,105,110,145,150],22)
txt(36,167,'測試集有 1,361 個主視窗實際修改的案例。每個案例與同一模板的正常擾動比較。')
txt(36,138,'完整病例表也分列實改像素數、位置、對比、造型。零改動案例保留在生成清單。')
txt(36,103,'弱對比的「斷線形」可只改變灰階。額外在測試模板做全對比、確認局部連通分量改變，')
txt(36,79,'Saab 選擇恢復在 26 個橋接、22 個斷線案例的 AUROC 分別為 0.747 與 0.475。')
pdf.showPage()
title(6,'相同誤報預算與相同通報數，是兩種比較')
cur=rd('froc_11');series=[]
for name,col in [('B3_A','#147467'),('M1_B','#486aac'),('M4','#c74b44'),('M5','#a58422')]:
    vals=[(float(a['fp_image']),float(a['recall'])) for a in cur if a['method']==name]
    series.append((vals,col))
frameplot(59,253,360,166,series,5,1);txt(58,438,'FROC　橫軸：每圖未配對警報　縱軸：瑕疵框召回率',12)
for j,(lab,col) in enumerate([('完整恢復 A（兩座標重疊）','#147467'),('完整恢復 B','#486aac'),('選方向恢復 M4','#c74b44'),('選像素恢復 M5','#a58422')]):txt(455,384-31*j,lab,13,col)
table(197,['方法','Top-1 命中','Top-3 命中','Top-5 命中','鎖定 FP/圖'],[[n,*[get(n,'top'+str(k))['hits'] for k in (1,3,5)],f"{float(get(n,'locked')['fp_image']):.2f}"] for n in ['B3_A','M1_B','M4','M5','B0']],[130,115,115,115,110],21)
txt(35,46,'原始絕對差 B0 的校準門檻是最高灰階差 255，嚴格大於時無警報。全通道 RMS 另列為 all。',10)
pdf.showPage()
title(7,'逆投影改進的是格子的排序，還是瑕疵的位置？')
mapping=rd('mapping_decomposition')
table(417,['檢查','選警報格子的分數','格內通報位置','命中／464'],[[v['family'],'中心 RMS' if 'center' in v['ranking'] else '逆投影峰值','視窗中心' if 'center' in v['position'] else '逆投影像素',v['hits']] for v in mapping],[88,225,190,100],22)
txt(35,172,'這是看過主比較後的診斷。在同一排序下，只換格內座標，命中數沒有改變。')
txt(35,140,'主尺度 M4 從中心法到逆投影法的差距，證據指向候選格子的排序。')
txt(35,110,'真實瑕疵只提供框，無法判斷框內哪個像素最準。合成資料才能計算 pixel IoU。')
txt(35,75,'464 框中，≤256 px² 有 0 框；257–1024 px² 有 113 框，M4 命中 2、M5 命中 6。')
pdf.showPage()
title(8,'同一張實圖：恢復影像與定位失敗案例')
case=rd('real_cases_11')
pick=lambda method:{(r['id'],int(j)) for r in case if r['method']==method and r['op']=='froc0.5' for j in r['matched'].split()}
for ri,(label,keys) in enumerate([('完整像素恢復命中，選方向漏掉',pick('B3_A')-pick('M4')),('選方向命中，完整像素恢復漏掉',pick('M4')-pick('B3_A'))]):
    if not keys:continue
    uid,j=sorted(keys)[0];r=next(r for r in manifest if r['id']==uid)
    t=image(r,'template');y=image(r,'image');_,v=registration(t,y);q,g=v['subpixel'];o,s,_=infer(t,q,m,11,keep_maps=True)
    box=boxes(r)[j][:4].astype(float)-np.tile([g['dx'],g['dy']],2)
    cx,cy=(box[:2]+box[2:])/2;lx=int(np.clip(cx-45,0,550));ly=int(np.clip(cy-45,0,550))
    panel=Image.new('RGB',(5*126,126),'white')
    for col,(lab,img) in enumerate([('正常模板',t),('待測影像',q),('完整恢復 A',quant(q-s['B3_A'])),('完整殘差 ×8',quant(8*abs(s['B3_A']))),('M4 殘差 ×8',quant(8*abs(s['M4'])))]):
        tile=Image.fromarray(img).convert('RGB');dr=ImageDraw.Draw(tile)
        dr.rectangle(tuple(box),outline='#38c971',width=1)
        crop=tile.crop((lx,ly,lx+90,ly+90)).resize((120,120),Image.Resampling.NEAREST);panel.paste(crop,(126*col,3))
        txt(35+135*col,383-196*ri,lab,11)
    panel.save(V/f'case_{ri+1}_{uid}.png');draw_img(panel,35,251-196*ri,665,133)
    txt(35,418-196*ri,label+'　板圖 '+uid+'，框 '+str(j),13)
txt(35,26,'綠框是標註範圍，殘差顯示使用固定倍率。M4 僅估計所選子空間的殘差。',10)
pdf.showPage()
title(9,'尺度結果改變方向，不能事後挑最大值')
sc=rd('scale_benchmark');tb=[]
for w in (3,5,7,9,11,13):
    v={r['method']:r for r in rd(f'real_metrics_{w}') if r['op']=='froc0.5'};cost=next(r for r in sc if int(r['w'])==w)
    tb.append([str(w)+'×'+str(w),v['M4']['hits'],v['M5']['hits'],f"{float(cost['median_score_cpu_ms']):.1f}",f"{float(cost['peak_rss_MiB']):.1f}"])
table(415,['尺度','Saab 命中','像素命中','共同計分 ms','行程峰值 MiB'],tb,[100,120,120,130,130],25)
txt(35,194,'成本為相同五項輸出，不含影像讀取及對位。不同尺度的步長及所選通道數也會變。')
txt(35,155,'13×13 的 Saab 命中較多，但為同一歷史集的尺度消融，沒有獨立確認。')
txt(35,117,'兩個乾淨目標的完整恢復器得到同樣 92 框。若重視 CPU 成本，先保留像素 Ridge。')
txt(35,76,'單獨方法計時、模型大小、完整矩陣理論大小及各影像耗時見 results 成本表。')
pdf.showPage()
title(10,'位移壓測與研究決策')
st=rd('stress')
table(418,['擾動','方法','正常誤報/圖','實圖召回','附近峰點誤差 px'],[[label,n,f"{float(a['normal_fp_image']):.2f}",f"{float(a['real_recall']):.1%}",f"{float(a['local_peak_error_px']):.1f}"] for k,label in [(-1,'無額外擾動'),(3,'水平 2 px'),(11,'斜向每軸 2 px'),(14,'感測雜訊')] for n in ('M4','M5') for a in [next(r for r in st if int(r['kind'])==k and r['method']==n)]],[145,80,135,115,160],23)
txt(35,172,'每種條件 8 對，四個來源各兩對。附近峰點誤差已知瑕疵附近範圍，全圖誤差另列。')
txt(35,133,'本輪證據支持保留「恢復目標」與「排名／位置拆解」作為方法比較。')
txt(35,97,'停止將 11×11 Saab 選方向恢復視為主要貢獻。13×13 若要續做，須先鎖定設定，')
txt(35,72,'取得新來源、真實正常重拍與更精細的標註，再獨立測試。')
pdf.showPage()
title(11,'補測：先在 40 張真實驗證圖選門檻，再用到 74 張測試圖')
txt(35,422,'主實驗完成後增加的轉移診斷。對 221 個驗證框，在每圖至多 0.5 個誤報下，')
txt(35,394,'挑命中最多、同分時警報最少的操作點。鎖定門檻後評估歷史測試集。')
tr=rd('validation_transfer')
table(342,['方法','驗證命中／221','測試命中／464','測試精確率','測試 FP/圖'],[[n,a['val_hits'],a['test_hits'],f"{float(a['test_precision']):.1%}",f"{float(a['test_fp_image']):.2f}"] for n in ['B3_A','M1_A','M1_B','M4','M5'] for a in [next(r for r in tr if r['method']==n)]],[105,145,150,120,120])
txt(35,158,'完整像素恢復與完整 Saab 恢復仍完全相同，乾淨目標各命中 68 框。')
txt(35,122,'較貼近真實影像的校準改善了完整恢復器的誤報控制，但只找回約 15% 的框。')
txt(35,86,'同一門檻轉移至新來源仍可能失效，此結果不能視為產線部署效能。')
pdf.showPage();pdf.save()
