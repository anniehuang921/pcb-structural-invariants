import os
from run import *
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader
from PIL import Image
pdfmetrics.registerFont(TTFont('zh',os.environ.get('CJK_FONT',str(Path.home()/'Library/Fonts/cwTeXQHei-Bold.ttf'))))
c=Canvas(str(HERE/'Matched_Motion_Report.pdf'),pagesize=(760,510))
def t(x,y,s,n=14,color='#263746'):
    c.setFont('zh',n);c.setFillColor(color);c.drawString(x,y,s)
def title(n,s):
    t(36,477,'PCB 結構約束實驗     /     科技輔助研究方法                                        '+str(n),11,'#157367')
    t(36,432,s,24)
def read(name):return list(csv.DictReader((OUT/(name+'.csv')).open()))
title(1,'像素變了一樣多，線路的寬度有沒有改變？')
example=np.load(OUT/'example.npy')
for j in range(4):
    a=Image.fromarray(example[j].astype('uint8')).resize((115,115),Image.Resampling.NEAREST)
    c.drawImage(ImageReader(a),40+176*j,255,115,115)
    t(40+176*j,230,['正常模板','純平移','局部缺料','兩處等量增減'][j],14)
t(36,177,'三張變化圖各自與左側模板相比，改動數量和灰階對比完全相同。')
t(36,146,'逐橫列數銅線像素。純平移時，一側少多少、另一側就多多少，這列的寬度不變。')
t(36,115,'若一列變窄、另一列變寬，全窗加總也會抵消。逐列先取絕對值，就能看出改變。')
t(36,69,'60 個受控配置中，H 在全部等量增減案例都給瑕疵較高分。等寬局部錯位則與平移同分。',12)
c.showPage();title(2,'換到真實模板，觀察範圍成了限制')
t(36,370,'74 張測試模板上，共有 232,064 個固定候選位置。')
t(36,331,'2,088 格（0.90%）可量到兩側邊界；標註框內的 5,549 個候選中心只有 57 格適用。')
t(36,284,'另在 40 張真實模板上合成 192 對平移與缺料，每對改動相同的 1–22 個像素。')
t(36,243,'方法                                缺料分數較高                 平手                    平移分數較高',13,'#157367')
for j,(n,label) in enumerate(zip(NAMES,['像素 RMS','完整 Saab 距離','整個視窗淨增減','逐截面 H'])):
    r=[a for a in read('template_injections') if a['method']==n];win=sum(int(a['win']) for a in r);tie=sum(int(a['tie']) for a in r)
    for x,s in zip((36,291,476,602),(label,str(win),str(tie),str(len(r)-win-tie))):t(x,209-28*j,s)
t(36,57,'這是可量到線寬的位置、人工植入缺料的結果。真實待測圖的整圖定位另見下一頁。',12)
c.showPage();title(3,'全圖定位：逐截面 H 沒有減少鎖定門檻的誤報')
t(36,375,'驗證組 40 對、221 框；測試組 74 對、464 框。每個警報中心最多配一個框。')
t(36,331,'方法                         鎖定門檻命中      鎖定門檻誤報      同誤報上限命中      同上限誤報',12,'#157367')
for j,(n,label) in enumerate(zip(NAMES,['像素 RMS','完整 Saab','全窗淨增減','逐截面 H'])):
    r={a['op']:a for a in read('metrics') if a['method']==n}
    for x,s in zip((36,234,376,524,670),(label,r['locked']['hits'],r['locked']['fp'],r['froc']['hits'],r['froc']['fp'])):t(x,295-30*j,s)
t(36,144,'同上限為最多 37 個未配對警報（0.5 個／圖）。這是測試曲線的比較，不能當作部署值。',12)
t(36,108,'74 張乾淨模板各做 16 種平移，所有方法在鎖定門檻均零警報，這一點沒有改善空間。',12)
t(36,67,'優先核對同一線段是否能在較大模板範圍觀察到兩側，再獨立驗證是否值得加回定位流程。',12)
c.showPage();c.save()
