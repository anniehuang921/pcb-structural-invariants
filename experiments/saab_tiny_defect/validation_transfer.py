"""Exploratory threshold transfer using real validation labels only; no refitting."""
from evaluation import *
from inference import infer
def main():
    model=dict(np.load(R/'model_11.npz'));val=[r for r in manifest if r['role']=='validation'];test=[r for r in manifest if r['role']=='test']
    names=json.loads((R/'pred_11/methods.json').read_text());scores=[];edges={n:[] for n in names}
    for r in val:
        t=image(r,'template');y=image(r,'image');_,v=registration(t,y);q,g=v['subpixel'];out,_,_=infer(t,q,model,11)
        scores.append(np.array([out[n][0] for n in names]))
        for n in names:edges[n].append(adjacency(coordinates(out[n][1],[g['dx'],g['dy']]),boxes(r)))
    s=np.array(scores);gt=sum(len(boxes(r)) for r in val);rows=[]
    for k,n in enumerate(names):
        vals=s[:,k,:];flat=vals.ravel();order=np.argsort(-flat,kind='stable');end=0;h=0;owners=[{} for r in val];best=(0,0,np.inf)
        while end<len(order) and flat[order[end]]>0:
            v=flat[order[end]]
            while end<len(order) and flat[order[end]]==v:
                f,j=divmod(int(order[end]),vals.shape[-1]);end+=1
                h+=int(add(j,edges[n][f],owners[f],set()))
            if end-h>len(val)*.5:break
            if h>best[0]:best=(h,end,v)
        vh,va,threshold=best;th=0;ta=0
        for r in test:
            with np.load(R/'pred_11'/(r['id']+'.npz')) as d:
                indices=np.flatnonzero(d['scores'][k]>=threshold)
                ta+=len(indices);th+=len(matching(indices,adjacency(coordinates(d['offsets'][k],d['shift']),boxes(r))))
        rows.append(dict(method=n,include_score_at_least=threshold,val_hits=vh,val_gt=gt,val_fp_image=(va-vh)/len(val),test_hits=th,test_recall=th/464,test_fp_image=(ta-th)/len(test),test_precision=th/ta if ta else ''))
    save('validation_transfer',rows)
if __name__=='__main__':main()
