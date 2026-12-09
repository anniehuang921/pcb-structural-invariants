"""Exploratory validation-only scale/compression diagnostics. No test access."""
from learn import *
from prepare import training
sys.path.insert(0,str(D))
from evaluate import events,choose
def inputs(delta,ctx,U,stats,rep,sc,dim):
    x=feat(delta,ctx,(rep,sc,'sa',False),U,stats)
    if not dim:return x
    idx=[];off=0
    for w in sc:
        a,b=np.indices((w,w))
        if rep=='dct':sub=np.lexsort((a.ravel(),(a+b).ravel()))[:dim]
        elif rep=='pixel':sub=np.linspace(0,w*w-1,dim).round().astype(int)
        else:sub=np.arange(dim)
        idx.extend(off+sub);idx.extend(off+w*w+sub);off+=2*w*w
    return x[:,idx]
def main():
    rows=[r for r in read(D/'split_manifest.csv') if r['role']=='validation'];training(rows,'/tmp/pcb_sup_val_samples.npz','validation_sampling.csv')
    train=np.load('/tmp/pcb_supervised_train.npz');val=np.load('/tmp/pcb_sup_val_samples.npz');U=transforms();stats=json.loads((M/'stats.json').read_text())
    tasks=[('saab',sc,0) for sc in [(7,),(11,),(13,),(7,11),(11,13),S]]+[(rep,S,16) for rep in ['saab','dct','pixel']]
    out=[];pred={};weights={};signed=[]
    for rep,sc,k in tasks:
        n=rep+'_'+'-'.join(map(str,sc))+'_k'+str(k)
        def x(ds):return inputs(ds['delta'],ds['context'],U,stats,rep,sc,k)
        tick=time.process_time();xt=x(train);targ=train['labels'];m=advanced(xt,targ,train['bags'],train['baglabels'],'mlp',.001) if not (rep=='saab' and sc==S and k==0) else dict(np.load(M/'saab_7-11-13_sa_mlp_0.001.npz'))
        weights[n]=m;pred[n]=[];np.savez(M/('exploratory_'+n+'.npz'),**m)
        row=dict(method=n,n_features=xt.shape[1],parameters=sum(np.size(a) for a in m.values()),training_with_features_s=time.process_time()-tick)
        for ds,xx,split in [(train,xt,'fit'),(val,x(val),'val')]:
            y=ds['labels'];v=score(xx,m);auc,ap=rankmetrics(v[y==1],v[y==0]);row[split+'_weak_auc']=auc;row[split+'_weak_ap']=ap
        out.append(row)
    edges=[];G=0
    for r in rows:
        t,y,sh,_,_=pair(r);p,_=centers(t,y);dc=patches(y.astype(np.int16)-t,p,13);cx=patches(t,p,13);b=gt(r);edges.append(adjacency(p+sh,b));G+=len(b)
        for (rep,sc,k),row in zip(tasks,out):
            n=row['method'];tic=time.process_time();pred[n].append(score(inputs(dc,cx,U,stats,rep,sc,k),weights[n]));row['feature_inference_cpu_sum_s']=row.get('feature_inference_cpu_sum_s',0)+time.process_time()-tic
    for row in out:
        t,h,f=events(np.stack(pred[row['method']]),edges,len(rows),G);row['validation_hits05']=int(h[f<=len(rows)*.5].max());row['gt']=G
    write(R/'exploratory_validation_only.csv',out)
if __name__=='__main__':main()
