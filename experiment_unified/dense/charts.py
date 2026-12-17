from core import *
from PIL import ImageFont,ImageDraw
ink='#142d44';light='#dce4ed';mut='#395a6b';teal='#00776a';brick='#ae411d';blue='#3266bc'
def draw(title,subtitle):
 global im,d
 im=Image.new('RGB',(1440,880),'white');d=ImageDraw.Draw(im)
 txt(58,62,title,43);txt(58,129,subtitle,29,mut)
def txt(x,y,t,n=29,c=ink,a='lm'):
 f=ImageFont.truetype(os.getenv('CJK','/System/Library/Fonts/STHeiti Medium.ttc'),n,index=int(os.getenv('FONTINDEX','1')))
 d.text((x,y),t,font=f,fill=c,anchor=a)
def plot():
 tb={(r['method'],r['op']):r for r in read(R/'all.csv')}
 draw('視窗有重疊，能找回更多斷線等瑕疵嗎？','11 × 11 視窗，每次移動步長不同。所有版本都讀取有效區內的每個像素。')
 for j,(t,a) in enumerate([('移動步長',55),('平均覆蓋',254),('命中框數  /  1,467',500),('召回率',1110),('誤報數',1275)]):txt(a,213,t,28,mut)
 for j,s in enumerate([11,5,4,2,1]):
    y=297+j*96;m=tb['O'+str(s),'curve'];t=int(m['tp'])
    txt(57,y,f'{s} px',36);txt(257,y,f'{count(11,s).mean():.2f} 次',33)
    d.rectangle((500,y-16,1000,y+16),light);d.rectangle((500,y-16,500+t*500/800,y+16),teal if s!=11 else brick)
    txt(1013,y,str(t),32);txt(1110,y,f"{100*float(m['recall']):.1f}%",33);txt(1277,y,m['fp'],32)
 txt(59,783,'歷史保留集 234 對，曲線診斷上限為每圖 0.5 個誤報。每列各自取操作點。',27,mut)
 txt(59,831,'移動 2 格與 4 格的群組重抽差異區間含零。不能認定 2 格最適合新板型。',27,mut)
 im.save('overlap.png')
def froc(items,file,title):
 draw(title,'234 對歷史保留影像，1,467 框。實線顯示同分整批納入後，在不同誤報預算下可達的最高召回率。')
 X=lambda x:130+int(x*1150);Y=lambda y:730-int(642*y)
 for y in np.arange(0,.81,.2):
    d.line((X(0),Y(y),X(1),Y(y)),light,2);txt(113,Y(y),f'{y:.0%}',26,mut,'rm')
 for x in [0,.25,.5,.75,1]:
    d.line((X(x),Y(0),X(x),Y(.8)),light if x!=.5 else '#8e9dae',2)
    txt(X(x),765,str(x),27,mut,'mm')
 for j,(job,name,label,col) in enumerate(items):
    a=np.load(R/job/'test'/(name+'_curve.npz'));x=np.linspace(0,1,1151);v=a['recall'][np.searchsorted(a['fpi'],x,side='right')-1]
    pts=[(130+k,Y(u))for k,u in enumerate(v)]
    d.line(pts,col,5);txt(130+310*j,180,label,27,col)
 txt(704,828,'平均每圖未配對警報數（FP/Image）',30,mut,'mm');im.save(file)
if __name__=='__main__':
 plot()
 froc([('o','O11','步長 11',brick),('o','O4','步長 4',teal),('o','O2','步長 2',blue),('o','O1','步長 1','#865ab5')],'FROC_overlap.png','同一模型，改變視窗移動步長')
 if len(sys.argv)>1:froc([('s1','A2','11 × 11 恢復',ink),('s2','A3','三尺度空間殘差',teal),('s2','A4','三尺度視窗能量',brick),('s2','A5','局部 SSIM',blue)],'FROC_methods.png','在相同的誤報預算下比較定位能力')
