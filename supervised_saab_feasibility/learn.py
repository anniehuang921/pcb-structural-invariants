from common import *
from itertools import product
def transforms():
    pack=np.load(M/'S0.npz');res={}
    for w in S:
        freq=np.arange(w)[:,None];a=np.cos(np.pi/w*freq*(np.arange(w)+.5))*np.sqrt(2/w);a[0]/=np.sqrt(2)
        for rep,U in [('pixel',np.eye(w*w)),('dct',np.kron(a,a)),('saab',pack['U'+str(w)])]:res[w,rep]=U.astype('f')
    return res
def parts(raw,rep,scales,U):
    a=raw.reshape(-1,13,13);out=[]
    for w in scales:
        k=(13-w)//2;v=np.ascontiguousarray(a[:,k:k+w,k:k+w].reshape(len(a),-1),dtype='f')
        out.append(v if rep=='pixel' else v@U[w,rep].T)
    return out
def feat(delta,ctx,spec,U,stats):
    rep,scales,mode,context=spec;blocks=[]
    for w,v in zip(scales,parts(delta,rep,scales,U)):
        v=v/stats[str(w)]
        if 's' in mode:blocks.append(v)
        if 'a' in mode:blocks.append(abs(v))
    if context:blocks.extend([a/255 for a in parts(ctx,rep,scales,U)])
    return np.column_stack(blocks).astype('f')
def specs():
    for rep in ['saab','pixel','dct']:
        for sc in [(7,),(11,),(13,),(7,11),(11,13),S]:
            for mode in ['s','a','sa']:
                yield rep,sc,mode,False
        yield rep,S,'sa',True
def key(spec):rep,sc,m,c=spec;return rep+'_'+'-'.join(map(str,sc))+'_'+m+('_ctx' if c else '')
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-30,30)))
def logistic(X,y,wd):
    # Full gradients from zero preserve orthogonal equivalence for signed inputs.
    weight=np.where(y,0.5/y.sum(),0.5/(len(y)-y.sum())).astype('f')
    u=np.ones(X.shape[1],dtype='f');u/=np.linalg.norm(u)
    for i in range(9):
        u=X.T@(weight*(X@u));u/=max(1e-12,np.linalg.norm(u))
    L=.25*(1+np.sum(weight*(X@u)**2))+wd
    w=np.zeros_like(u);c=0.;v=w.copy();b=c
    for i in range(60):
        err=weight*(sigmoid(X@v+b)-y);step=v-(X.T@err+wd*v)/L;cc=b-err.sum()/L
        mom=i/(i+3);v=step+mom*(step-w);b=cc+mom*(cc-c);w,c=step,cc
    return dict(w=w,b=np.float32(c))
def advanced(X,y,bag,by,family,wd):
    rng=np.random.default_rng(seed);d=X.shape[1]
    if family=='mlp':
        p=[(rng.normal(size=(d,64))*np.sqrt(2/d)).astype('f'),np.zeros(64,'f'),np.zeros(64,'f'),np.zeros(1,'f')]
    else:p=[np.zeros(d,'f'),np.zeros(1,'f')]
    m=[np.zeros_like(a) for a in p];v=[a.copy() for a in m];step=0
    for epoch in range(10):
        if family=='mlp':
            pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0);order=rng.permutation(np.r_[pos,rng.choice(neg,len(pos),replace=False)])
        else:order=rng.permutation(len(by))
        for idx in np.array_split(order,max(1,len(order)//128)):
            if family=='mlp':
                x=X[idx];h=np.maximum(0,x@p[0]+p[1]);e=(sigmoid(h@p[2]+p[3])-y[idx])/len(idx)
                dh=(e[:,None]*p[2])*(h>0);grad=[x.T@dh+wd*p[0],dh.sum(0),h.T@e+wd*p[2],np.array([e.sum()])]
            else:
                ids=bag[idx];valid=ids>=0;x=X[np.maximum(ids,0)];logits=np.where(valid,x@p[0]+p[1],-1e8);mx=logits.max(1)
                if family=='milmax':
                    pool=mx;f=x[np.arange(len(idx)),logits.argmax(1)]
                else:
                    ex=np.exp(logits-mx[:,None]);pool=mx+np.log(ex.sum(1)/valid.sum(1));f=np.einsum('ij,ijk->ik',ex/ex.sum(1)[:,None],x)
                e=(sigmoid(pool)-by[idx])/len(idx);grad=[f.T@e+wd*p[0],np.array([e.sum()])]
            step+=1
            for i,g in enumerate(grad):
                m[i]=.9*m[i]+.1*g;v[i]=.999*v[i]+.001*g*g
                p[i]-=.001*(m[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1e-8)
    return dict(zip(['w1','b1','w','b'] if family=='mlp' else ['w','b'],p))
def score(x,m):
    if 'w1' in m:x=np.maximum(0,x@m['w1']+m['b1'])
    return (x@m['w']+m['b']).reshape(-1)
def main():
    ds=np.load('/tmp/pcb_supervised_train.npz');d,c,y,bag,by=[ds[k] for k in ('delta','context','labels','bags','baglabels')];ok=y>=0;U=transforms()
    stats={str(w):float(np.sqrt(np.mean(a.astype(float)**2))) for w,a in zip(S,parts(d[ok],'pixel',S,U))}
    (M/'stats.json').write_text(json.dumps(stats));catalog=[];audit=[]
    for spec in specs():
        tick=time.process_time();X=feat(d,c,spec,U,stats);xs=np.ascontiguousarray(X[ok]);ys=y[ok].astype('f')
        families=[('lr',.001)]
        if spec[1]==S and spec[2]=='sa' and not spec[3]:
            families.extend([('lr',.02),('mlp',.001),('mlp',.02),('milmax',.001),('millse',.001)])
        for fam,wd in families:
            j=f'{key(spec)}_{fam}_{wd}';tic=time.process_time()
            m=logistic(xs,ys,wd) if fam=='lr' else advanced(X,y,bag,by,fam,wd)
            np.savez(M/(j+'.npz'),**m);pred=score(xs,m);auc,ap=rankmetrics(pred[ys==1],pred[ys==0])
            catalog.append(dict(name=j,rep=spec[0],scales=list(spec[1]),mode=spec[2],context=spec[3],family=fam,wd=wd))
            audit.append(dict(name=j,train_cpu_s=time.process_time()-tic,train_weak_auc=auc,train_weak_ap=ap,parameters=sum(np.size(a) for a in m.values()),bytes=(M/(j+'.npz')).stat().st_size))
    (M/'catalog.json').write_text(json.dumps(catalog,indent=1));write(R/'fit.csv',audit)
if __name__=='__main__':main()
