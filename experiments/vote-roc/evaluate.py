import csv,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,str(Path('../multi-structure').resolve()))
from run import assign,read,centers
OUT=Path('.')
def write(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def plot(name,series,xlabel,ylabel,log=False):
    im=Image.new('RGB',(920,620),'white');d=ImageDraw.Draw(im)
    font=ImageFont.load_default(size=18);title=ImageFont.load_default(size=26)
    d.text((65,19),name.replace('_',' '),font=title,fill='#162e3a')
    x0,x1,y0,y1=85,645,480,85
    def xpos(v):return x0+(x1-x0)*(np.log10(1+v)/np.log10(3201) if log else v)
    for y in np.linspace(0,1,6):
        yp=y0-(y0-y1)*y;d.line((x0,yp,x1,yp),fill='#cccccc');d.text((35,yp-10),f'{y:.1f}',font=font,fill='black')
    for x in ([0,1,10,100,1000,3000] if log else np.linspace(0,1,6)):
        xp=xpos(x);d.line((xp,y0,xp,y1),fill='#e6e6e6');d.text((xp-11,y0+9),f'{x:g}',font=font,fill='black')
    d.text((85,56),ylabel,font=font,fill='black');d.text((85,540),xlabel,font=font,fill='black')
    for j,(label,pts) in enumerate(series):
        color=['#686868','#0071a7','#c14e16','#00835c','#76409b'][j]
        path=[(xpos(x),y0-(y0-y1)*y) for x,y in pts]
        d.line(path,fill=color,width=3)
        if len(path)<20:
            for x,y in path:d.ellipse((x-3,y-3,x+3,y+3),fill=color)
        d.text((660,95+j*49),label,font=font,fill=color)
    im.save(name+'.png')

def main(root):
    src=Path('../finite-field/results');manifest=read(src/'manifest.csv')
    regs={r['id']:r for r in read(src/'registration.csv') if r['policy']=='subpixel'}
    with np.load('../six-checks/results/primary_scores.npz') as ar:
        sets={role:{r['id']:ar[r['id']].astype(float) for r in manifest if r['role']==role} for role in ('cal','normal','test')}
    cal=np.concatenate(list(sets['cal'].values()));meta={};allgt=0
    for r in manifest:
        if r['role']!='test':continue
        uid=r['id'];v=regs[uid];xy=centers(np.empty((640,640)),11)+[float(v['dx']),float(v['dy'])]
        boxes=np.loadtxt(root/'PCBData'/r['annotation'],dtype=int,ndmin=2)
        truth=np.zeros(len(xy),bool)
        for a,b,c,e,_ in boxes:truth|=(xy[:,0]>=a)&(xy[:,0]<c)&(xy[:,1]>=b)&(xy[:,1]<e)
        meta[uid]=xy,boxes,truth;allgt+=len(boxes)
    old=[r for r in read('../six-checks/results/thresholds.csv') if r['policy']=='subpixel']
    ts={'old':np.array([float(r['tau']) for r in old])}
    for p in [1,5,10]:ts[str(p)+'%']=np.quantile(cal,1-p/100,axis=0,method='higher')
    curve=[];params=[];area=[];per=[];rs=[];fs=[]
    truth=np.concatenate([meta[u][2] for u in sets['test']]);pos=truth.sum();neg=len(truth)-pos
    for name,t in ts.items():
        for j,r in enumerate(old):
            params.append(dict(setting=name,H=r['H'],tau=t[j],cal_trigger_rate=(cal[:,j]>t[j]).mean()))
        for m in [4,6]:
            votes={r:{u:(s[:,:m]>t[:m]).sum(1) for u,s in z.items()} for r,z in sets.items()}
            pts=[(0,0)];fppts=[(0,0)]
            chosen=next(k for k in range(1,m+2) if sum((v>=k).sum() for v in votes['cal'].values())<=6)
            for k in range(m,0,-1):
                total=hit=tp=0
                for uid,v in votes['test'].items():
                    xy,boxes,b=meta[uid];sel=v>=k
                    count=int(sel.sum());inside=int((sel&b).sum());found=len(assign(xy[sel&b],boxes))
                    total+=count;tp+=inside;hit+=found
                    per.append(dict(setting=name,m=m,k=k,id=uid,hits=found,alerts=count,gt=len(boxes)))
                rate=lambda r:sum((v>=k).sum() for v in votes[r].values())/len(votes[r])
                rr=(total-tp)/neg,tp/pos;ff=(total-hit)/len(meta),hit/allgt
                curve.append(dict(setting=name,m=m,k=k,selected=int(k==chosen),cal_fp=rate('cal'),normal_fp=rate('normal'),
                                  tile_fpr=rr[0],tile_tpr=rr[1],hits=hit,gt=allgt,alerts=total,precision=hit/total if total else '',fp_image=ff[0],recall=ff[1]))
                pts.append(rr);fppts.append(ff)
            pts.append((1,1))
            auc=np.trapezoid([y for x,y in pts],[x for x,y in pts])
            area.append(dict(setting=name,m=m,auc=auc,selected_k=chosen,positive_centers=pos,negative_centers=neg))
            if m==6:rs.append((name+f'  ({auc:.3f})',pts));fs.append((name,fppts))
    raw=np.concatenate([s[:,5] for s in sets['test'].values()]);vals,inv=np.unique(-raw,return_inverse=True)
    pp=np.r_[0,np.cumsum(np.bincount(inv,weights=truth))/pos];nn=np.r_[0,np.cumsum(np.bincount(inv,weights=~truth))/neg]
    auc=np.trapezoid(pp,nn);area.append(dict(setting='continuous H6',m=1,auc=auc,selected_k='',positive_centers=pos,negative_centers=neg))
    keep=np.unique(np.r_[np.arange(0,len(pp),max(1,len(pp)//800)),len(pp)-1])
    rs.append((f'H6 score ({auc:.3f})',list(zip(nn[keep],pp[keep]))))
    write('curves',curve);write('thresholds',params);write('auc',area);write('by_image',per)
    plot('Vote_count_ROC',rs,'False-positive rate (tile centers outside annotated boxes)','True-positive rate (tile centers inside annotated boxes)')
    plot('Vote_count_FROC',fs,'Unmatched points / test image (log1p axis)','Fraction of 164 boxes hit')
if __name__=='__main__':main(Path(sys.argv[1]))
