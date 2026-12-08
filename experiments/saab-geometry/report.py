import os,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader
from run_saab import HERE,OUT,read,pcb
pdfmetrics.registerFont(TTFont('zh',os.environ.get('CJK_FONT',str(Path.home()/'Library/Fonts/cwTeXQHei-Bold.ttf'))))
pdf=Canvas(str(HERE/'Saab_Geometry_Report.pdf'),pagesize=(720,540))
pdf.setTitle('Saab 特徵與 PCB 幾何約束比較')
def line(x,y,s,size=13,col='#263c46'):
    pdf.setFillColor(col);pdf.setFont('zh',size);pdf.drawString(x,y,str(s))
def page(n,title):
    line(32,501,'科技輔助研究方法   /   Mini-Thesis                                      DEEPPCB     '+str(n),11,'#177467')
    line(32,460,title,25)
def table(y,headers,rows,widths):
    for i,row in enumerate([headers]+rows):
        x=36
        for item,w in zip(row,widths):
            line(x,y,item,12,'#157165' if i==0 else '#263c46');x+=w
        y-=22
    return y
def end():pdf.showPage()
R=read(OUT/'metrics.csv')
get=lambda role,m,op:next(r for r in R if (r['role'],r['method'],r['op'])==(role,m,op))
page(1,'幾何約束有學到形狀，但沒有提升低誤報偵測')
line(36,411,'每張最多 0.5 個誤報時，真實 PCB 上能找回幾個瑕疵框？',17)
table(365,['方法','歷史 24 對 / 164 框','新增 24 對 / 160 框'],[[n,get('test',m,'froc05')['hits'],get('extra',m,'froc05')['hits']] for m,n in [('A1','A1　完整 Saab 距離'),('A2','A2　正常加權距離'),('C4','C4　三種幾何約束'),('random','同容量隨機投影'),('A1_plus_C4','A1 加入 C4（探索）')]], [270,180,200])
line(36,195,'新增組 C4 的 3 框都與 A1 不同，但同時失去 A1 的 21 框。',15)
line(36,163,'同一誤報預算下，找到不同個案可以證明互補，無法單獨證明整體改善。')
line(36,130,'研究決策：保留六種原始檢查作基準，停止把本版 Saab 幾何融合當作主貢獻。')
line(36,62,'此頁讀取實圖 FROC 的操作點。預先校準門檻的結果見第 4 頁。',10)
end()
page(2,'怎麼讓比較公平？')
for y,n,msg in [(400,'01','正常模板 12 張，各抽 512 個 11×11 區塊，學出一組正交基底。'),(343,'02','每對影像先檢查對位，必要時才平移，再取相同的 3,136 個候選中心。'),(286,'03','A 比較特徵距離，B 把特徵還原後跑原六項檢查，C 在特徵中找幾何變化。'),(229,'04','另用 12 張正常模板與模擬重拍定門檻；另 12 張模擬正常對供核對。'),(172,'05','在兩批真實影像各自評估。每個候選中心最多配一個框，每個框最多命中一次。')]:
    line(38,y,n,20,'#167769');line(83,y,msg,12)
line(36,99,'資料限制：補測的 group20085 來自同一公開資料集。框內可能包括正常背景。')
line(36,72,'全程 CPU。資料清單、解碼影像雜湊與每張圖的位移保存在 results。',11)
end()
page(3,'完整轉換保留原六項判斷，壓縮會移動警報位置')
line(36,416,'72 對完整重建後，8-bit 像素完全相同。六種分數、排序與定位全部相同。',14)
table(359,['維度','待測圖平均 RMSE','單像素能量保留','H2 線寬 Top-5 重合度'],[['121','< 0.000001','100%','100%'],['64','6.65','52.9%','69.8%'],['32','10.05','26.4%','46.6%']],[90,165,155,220])
line(36,239,'重合度是原圖與還原圖 Top-5 位置的交集數除以聯集數，跨影像加總。')
line(36,209,'單像素能量是 121 個位置各放一個單位變化後，平均保留的平方長度。')
line(36,162,'壓縮讓警報位置改變，個別排名仍可能改善。歷史集 H5 的 Top-5 命中數',14)
line(36,134,'從完整 69 框變成 64 維 68 框、32 維 70 框。主實驗因此保留完整維度。')
line(36,80,'完整特徵 L2 距離與原像素 L2 距離相同，換基底本身沒有產生額外觀測。')
end()
page(4,'前五名、校準門檻和 FROC 分別回答什麼？')
table(410,['組別 / 方法','Top-5 命中','Top-5 準確率','鎖定門檻命中','鎖定 FP/圖'],[[label+' / '+m,r['hits'],f"{float(r['precision']):.1%}",s['hits'],f"{float(s['fp_image']):.2f}"] for role,label in [('test','歷史'),('extra','新增')] for m in ['A1','A2','C4','random'] for r,s in [(get(role,m,'top5'),get(role,m,'locked'))]],[140,110,140,130,120])
line(36,176,'例如歷史 C4 前五名發出 120 次警報，14 次配上瑕疵框，其餘 106 次計為誤報。')
line(36,140,'鎖定門檻沿用人工正常校準。A1 在歷史集找回 162 框，同時每圖誤報 105.17 次。')
line(36,105,'校準資料的每張 0.5 個警報上限，無法保證實際板圖也維持相同誤報率。')
line(36,69,'完整 H1～H6、各降維與控制組的三種操作點見 metrics.csv。')
end()
curves=read(OUT/'curves.csv')
def plot(role,typ,x0,y0):
    width,height=252,131
    xmax=1 if typ=='ROC' else 5
    pdf.setStrokeColor('#bccac8');pdf.rect(x0,y0,width,height)
    line(x0,y0+height+9,('歷史' if role=='test' else '新增')+'  '+typ,12)
    for m,color in [('A1','#147567'),('A2','#b06d11'),('C4','#cf4351'),('random','#53658e')]:
        vals=[(float(r['x']),float(r['y'])) for r in curves if r['role']==role and r['method']==m and r['curve']==typ]
        p=pdf.beginPath();p.moveTo(x0,y0)
        for x,y in vals:
            if x>xmax:break
            p.lineTo(x0+x/xmax*width,y0+y*height)
        pdf.setStrokeColor(color);pdf.drawPath(p)
    line(x0-12,y0-1,'0',9);line(x0-12,y0+height-5,'1',9)
    line(x0,y0-15,'0',9);line(x0+width-5,y0-15,str(xmax),9)
page(5,'ROC 看所有中心，FROC 看實際警報能配到多少框')
for i,role in enumerate(['test','extra']):
    for j,typ in enumerate(['ROC','FROC']):plot(role,typ,55+320*j,268-187*i)
for i,(n,col) in enumerate([('A1','#147567'),('A2','#b06d11'),('C4','#cf4351'),('隨機','#53658e')]):line(61+i*72,39,n,12,col)
line(344,39,'左：偽陽率 / 真陽率　右：每圖誤報 / 框召回',11)
end()
page(6,'合成幾何學到了什麼？')
line(35,407,'把變化量調成相同大小，再問模型可否分辨目標幾何與另外兩種變化。')
table(353,['檢查器','受控改動','對其他瑕疵 AUC','對正常擾動 AUC'],[['C1 連續性','橫向切斷一段線','0.788','0.838'],['C2 線寬','局部單側加寬或侵蝕','0.701','0.940'],['C3 淨距','相鄰兩線的空隙縮小','0.689','0.613']],[125,190,151,160])
line(36,229,'C2 與 C3 可能觀測到完全相同的像素變化。要分辨「線變寬」和「間距縮小」，')
line(36,202,'還需要知道改動位於哪一條線、旁邊有沒有第二條線。只看特徵差會丟掉這個背景。')
line(36,158,'在鎖定門檻下，歷史集僅 1 個位置有兩項幾何規則同時觸發；新增組為 0。')
line(36,125,'三者取最大值的 C4 代表任一檢查強烈反應，不能解讀為三種幾何判斷一致。')
line(36,80,'這組實驗使用實數投影。沒有測試 GF(257) 的候選集合交集。')
end()
page(7,'實際板圖上，哪些位置被排進前五名？')
s=np.load(OUT/'scores.npz');xy=np.load(OUT/'coordinates.npz')
names=json.loads((OUT/'methods.json').read_text());gt=json.loads((OUT/'labels.json').read_text())
rr={r['id']:r for r in read(OUT/'manifest.csv')}
cases=read(OUT/'hits.csv')
for j,(a,b) in enumerate([(0,1),(1,0)]):
    ca={(r['id'],int(r['box'])):int(r['hit']) for r in cases if r['role']=='extra' and r['op']=='top5' and r['method']=='C4'}
    aa={(r['id'],int(r['box'])):int(r['hit']) for r in cases if r['role']=='extra' and r['op']=='top5' and r['method']=='A1'}
    uid,idx=next(k for k in sorted(ca) if aa[k]==a and ca[k]==b)
    box=gt[uid][idx];cx=(box[0]+box[2])//2;cy=(box[1]+box[3])//2
    frame=Image.fromarray(pcb.read(rr[uid]['image'])).convert('RGB')
    left=max(0,min(cx-62,frame.width-125));up=max(0,min(cy-62,frame.height-125))
    for i,method in enumerate(['A1','C4']):
        im=frame.copy();dr=ImageDraw.Draw(im);dr.rectangle(box[:4],outline='#20ca73',width=2)
        v=s[uid][:,names.index(method)]
        for k in np.argsort(-v,kind='stable')[:5]:
            if v[k]<=0:continue
            x,y=xy[uid][k];dr.ellipse((x-3,y-3,x+3,y+3),fill='#f74635')
        im=im.crop((left,up,left+125,up+125))
        pdf.drawImage(ImageReader(im),50+144*i,250-166*j,128,128)
        line(52+144*i,384-166*j,method,12)
    line(362,336-166*j,'板圖 '+uid+'   標註框 '+str(idx),14)
    line(362,302-166*j,'只有 '+('C4' if b else 'A1')+' 的候選中心配到這個框。',13)
line(50,47,'綠框為資料集標註，紅點為全圖前五名中落在裁圖內的中心。兩邊顯示相同位置。',11)
end()
page(8,'CPU 成本與研究判斷')
bench=read(OUT/'benchmark.csv')
table(401,['方法','每對 CPU 中位數（毫秒）','獨立行程峰值記憶體（MiB）'],[[r['method'],f"{float(r['median_cpu_ms']):.1f}",f"{float(r['peak_rss_MiB']):.1f}"] for r in bench],[145,210,280])
line(36,181,'模型檔 138,270 bytes，含完整基底、有效偏置、正常尺度、幾何與控制組投影。')
line(36,148,'完整轉換通過等價性檢查。降維損失依位置與檢查類型而異。')
line(36,115,'在兩組真實資料的低誤報操作點，本版幾何投影均落後簡單距離與同容量控制。')
line(36,83,'若再研究，應檢驗模板幾何能否分辨「同一個差值、不同線路背景」的案例。')
end();pdf.save()
