"""Report post-hoc overlap without using labels to recalibrate any detector."""
from collections import Counter,defaultdict
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from run import OUT,PARENT,pcb,read,save

def main():
    by=defaultdict(lambda:np.zeros(8,int))
    for r in read(OUT/'overlap_counts.csv'):by[r['role'],r['policy'],r['part']][int(r['mask'])]+=int(r['n'])
    out=[]
    for (role,pol,part),counts in by.items():
        for a,b in ((0,1),(0,2),(1,2)):
            tab=np.zeros((2,2),int)
            for k,n in enumerate(counts):tab[int(bool(k&(1<<a))),int(bool(k&(1<<b)))]+=n
            n00,n01,n10,n11=map(int,tab.ravel())
            den=((n11+n10)*(n11+n01)*(n00+n10)*(n00+n01))**.5
            out.append(dict(role=role,policy=pol,part=part,A=a+1,B=b+1,both=n11,only_A=n10,only_B=n01,
                phi=(n11*n00-n01*n10)/den if den else '',jaccard=n11/(n11+n10+n01) if n11+n10+n01 else ''))
    save('correlations',out)
    boxgroups=defaultdict(dict);cl=defaultdict(list)
    for r in read(OUT/'boxes.csv'):
        boxgroups[r['id'],r['box'],r['policy']][r['method']]=int(r['hit'])
        cl[r['policy'],r['method'],r['cl']].append(int(r['hit']))
    save('by_class',[dict(policy=p,method=m,class_id=k,hits=sum(v),gt=len(v),recall=sum(v)/len(v)) for (p,m,k),v in cl.items()])
    joint=Counter()
    for (_,_,p),v in boxgroups.items():
        joint[p,'individual',v['M1']+2*v['M2']+4*v['M3']]+=1
        joint[p,'GF_D2',v['GF_center']+2*v['M5']]+=1
    save('box_overlap',[dict(policy=p,family=f,mask=m,boxes=n) for (p,f,m),n in joint.items()])
    lookup={r['id']:r for r in read(PARENT/'results/manifest.csv')}
    pred=read(OUT/'predictions.csv')
    dest=OUT/'examples';dest.mkdir(exist_ok=True); index=[]
    for method in dict.fromkeys(r['method'] for r in pred):
        cards=[];ns=Counter()
        for row in pred:
            if row['method']!=method:continue
            ident=row['id'];ref=lookup[ident];pts=json.loads(row['xy_query']);owner=json.loads(row['matched_points'])
            boxes=np.loadtxt(pcb.ROOT/'PCBData'/ref['annotation'],dtype=int,ndmin=2)
            q=Image.fromarray(pcb.read(ref['image'])).convert('RGB')
            for j,box in enumerate(boxes):
                hit=str(j) in owner;kind='hit' if hit else 'miss'
                if ns[kind]>=3:continue
                l,b,r,t,c=map(int,box);x=(l+r)//2;y=(b+t)//2
                im=q.crop((x-52,y-52,x+52,y+52)).resize((208,208),Image.Resampling.NEAREST)
                draw=ImageDraw.Draw(im);draw.rectangle(tuple(2*z for z in (l-x+52,b-y+52,r-x+52,t-y+52)),outline='lime',width=2)
                for px,py in pts:
                    xx=2*(px-x+52);yy=2*(py-y+52)
                    if 0<=xx<208 and 0<=yy<208:draw.ellipse((xx-3,yy-3,xx+3,yy+3),outline='red',width=2)
                cards.append((kind,im,f'{ident}  box {j}  class {c}'))
                ns[kind]+=1;index.append(dict(method=method,kind=kind,id=ident,box=j,cl=c))
        page=Image.new('RGB',(656,542),'white');d=ImageDraw.Draw(page);font=ImageFont.load_default(size=17)
        for i,kind in enumerate(('hit','miss')):
            chosen=[x for x in cards if x[0]==kind]
            y=12+264*i
            d.text((8,y),method+' / '+kind+(' / none observed' if not chosen else ''),font=font,fill='black')
            for j,(_,im,label) in enumerate(chosen):
                x=8+216*j;page.paste(im,(x,y+24));d.text((x,y+235),label,fill='black')
        page.save(dest/(method+'.png'))
    save('example_index',index)
if __name__=='__main__':main()
