"""Build the Chinese PDF. Argument is a CJK TrueType font."""
import sys
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from run import read,OUT
pdfmetrics.registerFont(TTFont('CJK',sys.argv[1]))
c=canvas.Canvas('Structural_Checks.pdf',pagesize=A4)
c.setTitle('多重結構約束與真實 PCB 瑕疵定位')
def txt(x,y,s,size=12,color='#193446'):
    c.setFont('CJK',size);c.setFillColor(HexColor(color));c.drawString(x,y,s)
def group(y,s):
    for row in s.splitlines():txt(40,y,row);y-=21
def head(n,title):
    txt(38,791,'科技輔助研究方法   /   DeepPCB   /   24 對影像、164 個框',11,'#19766c')
    txt(38,748,title,22);txt(39,33,'多重結構約束實驗     ·     主尺度 11×11     ·     CPU',10)
    txt(522,33,str(n)+' / 4',10)
def sub(y,s):txt(40,y,s,16,'#19766c')
head(1,'哪些規則看見了同一個瑕疵？')
group(697,'研究假設：同一處缺陷可能同時破壞不同結構。先對齊兩張板圖，在兩張\n圖的同一位置切窗。每個格心最多得到三票，每種物理規則只投一票。')
sub(622,'三條規則各自在量什麼？')
group(589,'H1 連續性。模板裡能從一側走到另一側的亮線，在待測圖裡還走得通嗎？\n四個方向分別檢查；若缺口旁邊還能繞路，這條規則可能看不見缺口。')
group(524,'H2 線寬。先看直線朝哪個方向延伸，再橫跨線路量寬度。三條截面取中位數。\n中心不在線上、轉角或分岔不清、兩側超出小窗，都可能量不到。')
group(460,'H3 灰階結構。各自扣掉平均亮度，再比較明暗圖案是否一致。理想情況下，\n整張變亮或等比例增強對比不會觸發；邊緣移位或灰階截斷仍會影響分數。')
sub(375,'檢查器各自找到不同的框')
for j,(lab,n) in enumerate([('只有連續性',45),('只有線寬',4),('只有灰階結構',8),('連續性與灰階結構',2),('三者都沒找到',105)]):
    y=330-j*40;txt(42,y,lab);c.setFillColor(HexColor('#448b80'));c.rect(206,y-1,n*2.1,13,stroke=0,fill=1);txt(218+n*2.1,y,str(n))
group(98,'同一框裡可能有許多格心。兩種方法都命中一個框，也可能各自指向不同位置。')
c.showPage();head(2,'兩票比較可靠嗎？要看付出了多少漏檢')
r=[x for x in read(OUT/'summary.csv') if x['role']=='test' and x['policy']=='subpixel' and x['w']=='11']
lookup={x['method']:x for x in r}
for x,s in zip([40,246,319,390,471],['方法','命中','警報','精確率','誤報／圖']):txt(x,686,s,12,'#19766c')
for i,(key,label) in enumerate([('M0','上輪有限體行列交集'),('M1','H1 連續性'),('M2','H2 線寬'),('M3','H3 灰階結構'),('M4','至少一票'),('M5','至少兩票'),('M6','三票'),('M7','重複 H1 三次'),('matched_D2','兩票另行校準'),('RMS_center','灰階差分，格心')]):
    d=lookup[key];percent=f"{100*float(d['precision']):.1f}%" if d['precision'] else '無警報'
    for x,s in zip([40,246,319,390,471],[label,d['hits'],d['alerts'],percent,f"{float(d['fp_image']):.2f}"]):txt(x,654-32*i,s)
sub(293,'比較時要分清楚兩種門檻')
group(257,'固定單項門檻再投票：連續性命中 47 框，聯集命中 59 框，要求兩票只剩 1 框。\n兩票的精確率 50% 來自 2 次警報，其中 1 次正確。')
group(194,'給每個方法同樣校準誤報上限：兩票另行校準後命中 50 框，但每圖誤報 10.79，\n高於連續性單項的 3.67。12 張校準圖用模擬重拍，現場誤報仍無法從它保證。')
group(127,'所有定位都是預測點落入人工標註框，最多一對一配對。框裡也包含正常線路。')
c.showPage();head(3,'看實圖：連續性找得到什麼、又漏掉什麼？')
c.drawImage(str(OUT/'examples/M1.png'),38,234,width=518,height=428)
group(693,'綠框為人工標註，紅圈為預測點。上排是命中案例，下排是漏檢案例。')
group(202,'H1 在原先期待的斷線只命中 1/37、邊緣缺口 1/31，卻命中 22/24 個多餘銅箔框。\n目前檢查的是亮相的局部連通性；缺陷類型和物理銅相仍需要獨立驗證。')
group(130,'完整案例資料夾為每個方法保存可取得的命中與漏檢。全程沒有警報的方法\n無法產生命中圖例，資料夾保留空白列供核對。')
c.showPage();head(4,'哪些部分可以相信？下一個實驗怎麼選？')
sub(690,'線寬的主要問題是量不到')
group(652,'校準集 37,632 個視窗中，有效寬度量測為 0。測試有 75,264 個視窗，只有\n575 個能量；落在框內的 1,913 個格心中，僅 9 個可量。此版線寬未充分校準。')
sub(567,'對位、尺度與有限體支線')
group(528,'24 對中僅 1 對通過修正門檻。原始、整數、次像素策略的連續性都命中 47 框。\n7、9、11、13 四種尺度，連續性分別命中 70、58、47、38 框，對應每圖誤報\n28.17、5.88、3.67、1.88。縮小視窗帶來更多候選，也提高誤報。')
group(437,'有限體支線保留行列解碼。將其與固定兩票結果取聯集，警報從 2 增至 14，\n命中仍為 1。沒有證據支持有限體為本批實圖提供額外正確定位。')
sub(349,'值得繼續的是規則互補；同格強制兩票未達標')
group(311,'下一步先取得同版型良品實體重拍，標清楚線路的亮暗相，在正常校準資料確認\n寬度確實可量。再用新來源檢驗，缺口中心和兩側邊緣是否在同段線路不同\n位置各有反應，並在評估前固定容許距離、事件配對規則與誤報預算。')
group(197,'本次是真實基準上的配對重分析。之前已看過此測試集；框只能評估位置命中，\n無法驗證實際缺口尺寸或像素分割。完整逐框、分數與測量成本均附於專案。')
c.save()
