from inference_new import *
from synth_eval import rankmetrics
def local(ms,cal,x,y,xy):
    maps={}
    for w in SCALES:
        out=evaluate_patch(ms[w],crop(x,w),crop(y,w),xy,SINGLE if w==11 else BASE)
        i=(w-7)//2;maps[w]={n:abs(a.reshape(-1,w,w)[:,i:i+7,i:i+7]) for n,a in out.items()}
    return {n:a.max((1,2)) for n,a in fused(maps,cal).items()}
def run():
    ms={w:load(w) for w in SCALES};cal=calibrate(ms);rows=[];cases=[];ct={}
    for role in ('validation','test'):
        x,n,e,y=np.load(OLD/f'results/synthetic_{role}.npz')['images'];meta=read(OLD/f'results/synthetic_{role}.csv');xy=np.array([[int(r['px'])-int(r['ox']),int(r['py'])-int(r['oy'])] for r in meta])
        ns=local(ms,cal,x,n,xy)
        if role=='validation':
            ct={k:np.quantile(a,.99,method='higher') for k,a in ns.items()};continue
        js=local(ms,cal,x,y,xy);clean=local(ms,cal,x,x,xy)
        g=gate(crop(x,11));mask=y[:,5:12,5:12]!=n[:,5:12,5:12];keep=mask.any((1,2))
        groups={'all':keep}
        for j in range(4):groups['structure'+str(j)]=keep&(g==j)
        for key in ('shape','amp','location','nuisance'):
            for val in sorted({r[key] for r in meta}):groups[key+'='+val]=keep&np.array([r[key]==val for r in meta])
        for k,a in js.items():
            b=ns[k]
            for group,ix in groups.items():
                if not ix.any():continue
                p,q=a[ix],b[ix];auc,ap=rankmetrics(p,q);tau=np.sort(q)[-int(.01*len(q))-1]
                rows.append(dict(method=k,group=group,n=len(q),auc=auc,ap=ap,recall_fpr01=(p>tau).mean(),actual_fpr=(q>tau).mean(),locked_recall=(p>ct[k]).mean(),locked_fpr=(q>ct[k]).mean(),normal_median=np.median(q),normal_q95=np.quantile(q,.95),defect_median=np.median(p),defect_q95=np.quantile(p,.95)))
            for i in np.flatnonzero(keep):cases.append(dict(method=k,i=i,normal=b[i],joint=a[i],clean=clean[k][i],modified=mask[i].sum()))
    save('synthetic',rows);save('synthetic_cases',cases)
    # Verified macro-contrast breaks and bridges, reconstructed in original 17x17 context.
    topo=np.load(OLD/'results/topology_challenge.npz');tm=read(OLD/'results/topology_cases.csv')
    idx=np.array([int(r['id']) for r in tm]);xx=x[idx].copy();nn=n[idx].copy();yy=nn.copy()
    yy[:,3:14,3:14]=topo['joint'].reshape(-1,11,11)
    a=local(ms,cal,xx,yy,xy[idx]);b=local(ms,cal,xx,nn,xy[idx]);out=[]
    for shape in ('break','bridge'):
        ix=np.array([r['shape']==shape for r in tm])&(yy[:,5:12,5:12]!=nn[:,5:12,5:12]).any((1,2))
        for k,p in a.items():
            auc,ap=rankmetrics(p[ix],b[k][ix]);out.append(dict(shape=shape,method=k,n=ix.sum(),auc=auc,ap=ap))
    save('topology',out)
    # Exact 11x11 L2 pairs. Known position; changed pixels always same contrast.
    out=[]
    for width in (4,5,6):
        for shift in (-2,-1,1,2):
            for transpose in (0,1):
                for lo,hi in ((0,255),(70,180),(110,145)):
                    mask=np.zeros((11,11),bool);left=(11-width)//2;mask[:,left:left+width]=1
                    move=np.roll(mask,shift,axis=1);notch=mask.copy();amt=np.count_nonzero(mask!=move)
                    points=[(i,j) for i in sorted(range(11),key=lambda i:abs(i-5)) for j in range(left,left+width)]
                    for i,j in points[:amt]:notch[i,j]=False
                    X,P,Q=[np.where(k.T if transpose else k,hi,lo).reshape(1,121).astype(float) for k in (mask,move,notch)]
                    assert np.linalg.norm(X-P)==np.linalg.norm(X-Q)
                    vals=evaluate_patch(ms[11],np.repeat(X,2,0),np.vstack([P,Q]),np.zeros((2,2),int),SINGLE)
                    for k,v in vals.items():
                        s,h=abs(v).max(1).round(7);out.append(dict(width=width,shift=shift,transpose=transpose,contrast=hi-lo,method=k,normal=s,defect=h,win=float(h>s)+.5*float(h==s)))
    save('equal_energy',out)
if __name__=='__main__':run()
