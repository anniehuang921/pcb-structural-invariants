from verify import *
from PIL import Image,ImageDraw,ImageFont
from collections import Counter
def font(size):return ImageFont.truetype('/System/Library/Fonts/STHeiti Light.ttc',size)
ink='#132F40';colors=['#6365A6','#C66B33','#087567','#233342']
def froc():
 im=Image.new('RGB',(1400,900),'white');d=ImageDraw.Draw(im)
 d.text((75,38),'相同誤報預算下，哪一種方法能找到更多框？',ink,font(42))
 f=read(R/'froc.csv');r=np.load('../dense/results/s1/test/A2_curve.npz')
 x=lambda p:150+int(p*575);y=lambda p:765-int(p*570)
 for i in range(6):
    v=i/5;d.line((150,y(v),1300,y(v)),'#D8E4E2',2);d.text((126,y(v)),str(20*i)+'%',ink,font(24),anchor='rm')
 for i in range(5):d.text((x(i/2),795),str(i/2),ink,font(25),anchor='mm')
 d.text((150,155),'框召回率',ink,font(24));d.text((725,853),'每張圖允許的未配對警報數   FP / Image',ink,font(25),anchor='mm')
 d.line((x(.5),195,x(.5),765),'#AAABA7',3)
 for j,k in enumerate('abcd'):
    a=np.array([float(t['recall']) for t in f if t['model'].startswith(k)]).reshape(-1,201).mean(0) if k!='d' else r['recall'][np.searchsorted(r['fpi'],np.arange(201)/100,side='right')-1]
    color=colors[j];d.text((108+j*322,112),['A6a  線性','A6b  像素 MLP','A6c  Saab MLP','A2  舊版整窗'][j],color,font(28))
    d.line([(x(i/100),y(v)) for i,v in enumerate(a)],color,5);d.ellipse((x(.5)-7,y(a[50])-7,x(.5)+7,y(a[50])+7),fill=color)
 im.save(R/'FROC.png')
def examples(n='b0'):
 rows={r['id']:r for r in read('../protocol/manifest.csv') if r['role']=='test'}
 alarms=[r for r in read(R/'alarms.csv') if r['op']=='curve' and r['model']==n]
 diag=[r for r in read(R/'diagnostics.csv') if r['op']=='curve' and r['model']==n]
 im=Image.new('RGB',(1440,1010),'white');d=ImageDraw.Draw(im)
 d.text((48,32),'像素 MLP 逐案檢查   /   種子 20261217',ink,font(42))
 d.text((48,106),'青框為官方標註，橘色十字為警報。灰階殘差越亮表示分數越高。',ink,font(28))
 for i,h in enumerate(['正常模板','待測圖','分數圖','警報與標註']):d.text((386+285*i,193),h,ink,font(29),anchor='mm')
 opts=[('命中',[r for r in alarms if int(r['box'])>=0]),('未配對',[r for r in alarms if int(r['box'])<0]),('低於門檻',[r for r in diag if r['status']=='below']),('遭到抑制',[r for r in diag if r['status']=='suppressed'])]
 for j,(title,q) in enumerate(opts):
    if not q:continue
    r=q[0];i=r['id'];row=rows[i];b=np.loadtxt(D/row['annotation'],dtype=int,ndmin=2)
    if 'x' in r:x,y=int(r['x']),int(r['y'])
    else:
        X,Y,U,V,_=b[int(r['box'])];x,y=(X+U)//2,(Y+V)//2
    x,y=np.clip([x,y],48,592)-48;v=235+j*252
    d.text((45,v+62),title,ink,font(31));d.text((45,v+118),i,ink,font(25))
    a=score(decode(D/row['query'])[0].astype('f')/255,dict(np.load(M/(n+'.npz'))))
    for alarm in alarms:
        if alarm['id']==i:assert abs(a[int(alarm['y']),int(alarm['x'])]-float(alarm['score']))<1e-9
    t=decode(D/row['template'])[0];u=decode(D/row['query'])[0]
    for col,z in enumerate([t,u,np.clip(a*255,0,255).astype('B'),u]):
        p=Image.fromarray(z).convert('RGB');dd=ImageDraw.Draw(p)
        if col==3:
            for X,Y,U,V,_ in b:dd.rectangle((X,Y,U-1,V-1),outline='#00CED4')
            for h in alarms:
                if h['id']==i:
                    l,m=int(h['x']),int(h['y']);dd.line((l-3,m,l+3,m),'#FF6700');dd.line((l,m-3,l,m+3),'#FF6700')
        im.paste(p.crop((x,y,x+96,y+96)).resize((232,232),Image.Resampling.NEAREST),(270+285*col,v))
 im.save(R/'Cases.png')
if __name__=='__main__':froc();examples()
