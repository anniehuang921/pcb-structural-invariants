from common import *
import data
from restoration import crop
from tempfile import TemporaryDirectory
def restoration(rows):
    tick=time.process_time();rows=sorted(rows,key=lambda r:hashlib.sha256(r['id'].encode()).digest())
    basisrows,calrows=rows[::],rows[::5];calids={r['id'] for r in calrows};basisrows=[r for r in rows if r['id'] not in calids]
    def synth(records,n):
        data.manifest=[dict(role='fit',template='PCBData/'+r['template'],id=r['id']) for r in records]
        return data.generate('fit',n,seed+int(n==28))[0]
    with TemporaryDirectory() as tmp:
        data.R=Path(tmp);train=synth(basisrows,76);cal=synth(calrows,28)
    pack={}
    for w in S:
        x=crop(train[0],w);y=crop(train[3],w);U,b=basis(x);W,c=ridge(y@U.T+b,x@U.T+b)
        A=U.T@(np.eye(w*w)-W)@U;v=(b@(np.eye(w*w)-W)-c)@U
        a=crop(cal[1],w)@A+v
        for name,val in [('U',U),('A',A),('c',v),('q',max(1.,np.quantile(abs(a),.95)))]:pack[name+str(w)]=val
    np.savez(M/'S0.npz',**pack);write(R/'s0_fit.csv',[dict(train_templates=len(basisrows),cal_templates=len(calrows),patches=train.shape[1],cpu_s=time.process_time()-tick)])
def training(rows, archive="/tmp/pcb_supervised_train.npz", audit_name="training_sampling.csv"):
    rng=np.random.default_rng(seed);dif=[];ctx=[];labels=[];bags=[];baglabels=[];audit=[]
    for r in rows:
        t,y,sh,_,_=pair(r);p,strength=centers(t,y);q=p+sh;b=gt(r);d=y.astype(np.int16)-t
        neg=np.ones(len(p),bool);positive=[];pb=[]
        for x,h,X,H,_ in b:
            dx,dy=q.T;neg&=~((dx>=x-7)&(dx<X+7)&(dy>=h-7)&(dy<H+7))
            ids=np.flatnonzero((dx>=x)&(dx<X)&(dy>=h)&(dy<H))
            if not len(ids):continue
            coverage=np.maximum(0,np.minimum(dx[ids]+4,X)-np.maximum(dx[ids]-3,x))*np.maximum(0,np.minimum(dy[ids]+4,H)-np.maximum(dy[ids]-3,h))
            pos=ids[(coverage>=24.5)&(strength[ids]>0)]
            if len(pos):positive.append(pos[np.argmax(strength[pos])])
            # Keep the strongest plus a random sample, capped without repetition.
            best=ids[np.argmax(strength[ids])];rest=ids[ids!=best]
            bag=np.r_[best,rng.choice(rest,min(7,len(rest)),replace=False)].astype(int)
            pb.append((bag,X-x,H-h))
        safe=np.flatnonzero(neg);win=patches(t,p,7);mixed=(win.min(1)<128)&(win.max(1)>=128)
        negs=[]
        for region in [mixed,~mixed&(win[:,24]>=128),~mixed&(win[:,24]<128)]:
            ids=np.flatnonzero(region&neg)
            if len(ids):negs.extend(rng.choice(ids,min(len(ids),max(2,len(b))),replace=False))
        hard=safe[np.argsort(-strength[safe],kind='stable')[:len(b)]]
        negs=np.unique(np.r_[negs,hard]).astype(int)
        ids=list(positive)+list(negs);lab=[1]*len(positive)+[0]*len(negs)
        local=[]
        for bag,width,height in pb:
            for center in rng.permutation(safe)[:64]:
                rect=safe[(abs(q[safe,0]-q[center,0])<=width/2)&(abs(q[safe,1]-q[center,1])<=height/2)]
                if len(rect)>=len(bag):break
            else:continue
            strong=rect[np.argmax(strength[rect])];other=rect[rect!=strong]
            nb=np.r_[strong,rng.choice(other,len(bag)-1,replace=False)].astype(int)
            local.extend([bag,nb])
        used=np.unique(np.r_[ids,*local]).astype(int);base=len(labels);lookup={p:base+i for i,p in enumerate(used)}
        l=np.full(len(used),-1);l[np.searchsorted(used,ids)]=lab;labels.extend(l)
        for j,bag in enumerate(local):
            ix=[lookup[k] for k in bag];bags.append(ix+[-1]*(8-len(ix)));baglabels.append(1-j%2)
        dif.append(patches(d,p[used],13));ctx.append(patches(t,p[used],13))
        audit.append(dict(id=r['id'],gt=len(b),weak_positive=len(positive),negative=len(negs),bag_pairs=len(local)//2))
    np.savez(archive,delta=np.vstack(dif),context=np.vstack(ctx),labels=labels,bags=bags,baglabels=baglabels)
    write(R/audit_name,audit)
if __name__=='__main__':
    rows=[r for r in read(D/'split_manifest.csv') if r['role']=='fit']
    restoration(rows);training(rows)
