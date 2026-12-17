from assess import *
from PIL import ImageDraw,ImageFont
def getexample():
 for (r,p,s,b,e),(rg,pg,sg,bg0,eg) in zip(data('test','A2','s1'),data('test','A2_grid','s1')):
    if 0 not in e: continue
    j=e[0][0];x,y,X,Y,typ=b[j];u,v=p[0];i=r['id']
    a=np.load(H/f'A2_{i}.npy');cx,cy=(u-12)//11*11+17,(v-12)//11*11+17
    near=fixed();pool=near[(near[:,0]>=x)&(near[:,0]<X)&(near[:,1]>=y)&(near[:,1]<Y)]
    top=a[pool[:,1]-12,pool[:,0]-12].max()
    if top>.42 or not (x<=cx<X and y<=cy<Y) or s[0]<.78 or min(u,v,639-u,639-v)<48:continue
    t=decode(D/r['template'])[0];q=decode(D/r['query'])[0]
    if abs(float(t[v,u])-q[v,u])<180 or abs(float(t[cy,cx])-q[cy,cx])>20:continue
    print(i,j,[x,y,X,Y],typ,u,v,s[0],cx,cy,a[cy-12,cx-12],top,len(pool));yield (r,j,p[0],s[0],cx,cy,a,t,q,pool,b[j])
if __name__=='__main__':list(getexample())
def figure():
 r,j,(u,v),peak,cx,cy,a,t,q,pool,(x,y,X,Y,_) = next(getexample())
 assert r['id']=='90100019'
 im=Image.new('RGB',(1510,910),'white');d=ImageDraw.Draw(im)
 ink='#122C41';teal='#007567';mut='#446076';red='#C24326'
 def tx(x,y,z,n=34,c=ink,anc='mm'):
    font=ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',n,index=1)
    d.text((x,y),z,font=font,fill=c,anchor=anc)
 tx(50,55,'同一處斷線，為什麼只讀格心會漏掉？',48,ink,'lm')
 tx(50,121,'DeepPCB  90100019   /   同一張圖、同一個 A2 模型，只改變讀取分數的位置。',30,mut,'lm')
 xx,yy=325,180;sz=50;k=9
 for idx,(name,z) in enumerate(zip(['正常模板','待測圖  ·  線路中斷','模型算出的異常分數'],[t,q,a])):
    l=48+idx*480;top=234
    tx(l+225,188,name,34)
    if idx<2:pic=Image.fromarray(z[yy:yy+sz,xx:xx+sz]).convert('RGB')
    else:
        val=z[yy-12:yy-12+sz,xx-12:xx-12+sz];arr=np.clip(val[:,:,None]/.85,0,1)
        pic=Image.fromarray((np.array([15,38,64])*(1-arr)+np.array([255,208,51])*arr).astype('uint8'))
    im.paste(pic.resize((450,450),0),(l,top));d.rectangle((l,top,l+450,top+450),outline='#ACBACA',width=2)
    if idx<2:
        d.rectangle((l+(x-xx)*k,top+(y-yy)*k,l+(X-xx)*k-1,top+(Y-yy)*k-1),outline='#E16738',width=3)
    else:
        for px,py in pool:
            hx=l+(px-xx)*k+4;hy=top+(py-yy)*k+4
            d.ellipse((hx-8,hy-8,hx+8,hy+8),fill='#05A590',outline='white',width=3)
        hx=l+(u-xx)*k+4;hy=top+(v-yy)*k+4
        d.ellipse((hx-17,hy-17,hx+17,hy+17),outline='#FF583B',width=5)
 tx(273,735,'橘框內原本是連續的線路',29,mut)
 tx(753,735,'同一位置出現缺口',29,mut)
 tx(1233,735,'綠點是框內的 9 個固定格心',29,mut)
 tx(50,811,'只讀綠點，最高 0.094',37,teal,'lm')
 tx(587,811,'逐點檢查，紅圈處 0.834',37,red,'lm')
 tx(50,871,'用同一條 0.708 的警報線來說明，前者漏掉，後者命中。分數越高，模型認為越異常。',28,mut,'lm')
 im.save('PCB_real_example.png');im.resize((755,455)).save('/tmp/showexp.png')
