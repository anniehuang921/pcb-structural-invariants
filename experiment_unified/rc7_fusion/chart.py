from PIL import Image,ImageDraw,ImageFont
import csv
im=Image.new('RGB',(1560,850),'white');d=ImageDraw.Draw(im);ink='#1A3946'
def text(x,y,s,size=28,c=ink,anchor='lm'):d.text((x,y),s,c,ImageFont.truetype('/System/Library/Fonts/STHeiti Light.ttc',size),anchor=anchor)
text(60,60,'固定誤報預算後，哪種方法能找回更多瑕疵？',44)
rows=list(csv.DictReader(open('results/curves.csv')))
methods=['S13','A3','Max','Med','Min','Joint'];colors=['#182E50','#CB6305','#899E4C','#007D70','#9E629D','#A4ABB9']
for j,name in enumerate(['13×13','三尺度平均','至少一票','至少兩票','三票一致','聯合校準']):
 x=64+j*246;d.line((x,134,x+45,134),colors[j],8);text(x+55,134,name,26)
for k,b in enumerate([.5,2]):
 left=114+k*750
 X=lambda v:left+int(v/b*610)
 Y=lambda v:724-int(490*v/.8)
 for j in range(5):
    y=Y(j*.2);d.line((left,y,left+610,y),'#DDE5E6',2);text(left-15,y,f'{j*20}%',23,anchor='rm')
 for j in range(6):text(X(j*b/5),758,f'{j*b/5:.1f}',22,anchor='mm')
 for j in [5,4,2,1,0,3]:
    data=[(X(float(r['budget'])),Y(float(r['recall']))) for r in rows if r['method']==methods[j] and float(r['budget'])<=b]
    d.line(data,colors[j],4)
 text(left,194,'框召回率    /    ' + ['低誤報區間','延伸至每圖 2 個誤報'][k],27)
text(780,812,'平均每張圖允許的未配對警報數（FP/Image）',26,anchor='mm')
im.save('RC7_FROC.png')
