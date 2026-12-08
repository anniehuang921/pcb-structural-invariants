"""Paired ranking/location decomposition and isolated end-to-end timing."""
from evaluation import *
from inference import infer
import resource,time,subprocess
def decomposition():
    folder=R/'pred_11';names=json.loads((folder/'methods.json').read_text());rows=[]
    items=[r for r in manifest if r['role']=='test']
    for name in ('M4','M5'):
        for score_name,pos_name in [(name,name),(name+'_center',name+'_center'),(name+'_center',name),(name,name+'_center')]:
            pts=[];scores=[];edges=[]
            for r in items:
                with np.load(folder/(r['id']+'.npz')) as data:
                    s=data['scores'][names.index(score_name)]
                    pos=coordinates(data['offsets'][names.index(pos_name)],data['shift'])
                scores.append(s);edges.append(adjacency(pos,boxes(r)))
            s=np.array(scores);flat=s.ravel();order=np.argsort(-flat,kind='stable')
            h=0;end=0;owners=[{} for r in items];best=0;fp=0
            while end<len(order) and flat[order[end]]>0:
                v=flat[order[end]]
                while end<len(order) and flat[order[end]]==v:
                    f,p=divmod(int(order[end]),s.shape[1]);end+=1
                    h+=int(add(p,edges[f],owners[f],set()))
                if end-h>37:break
                best=h;fp=end-h
            rows.append(dict(family=name,ranking=score_name,position=pos_name,hits=best,fp=fp))
    save('mapping_decomposition',rows)
def bench(name):
    w=11;m=dict(np.load(R/'model_11.npz'));items=[r for r in manifest if r['role']=='test']
    # Deterministic image order, no GT, 16 images per method.
    values=[]
    def scorer(m,x,y,limited,grad):
        if name=='M4':
            sel=m['sel'];u=m['U'][sel];z=y@u.T+m['b'][sel]
            return {name:(z-z@m['M4']-m['M4c'])@u}
        if name=='M5':
            sel=m['pixel'];z=y[:,sel];a=np.zeros_like(y);a[:,sel]=z-z@m['M5']-m['M5c'];return {name:a}
        if name=='B3_A':return {name:y-y@m['pixelA']-m['pixelAc']}
        U=m['U'];z=y@U.T+m['b'];return {name:(z-z@m['saabA']-m['saabAc'])@U}
    for row in items[::5]:
        t=image(row,'template');q=image(row,'image');start=time.process_time();_,v=registration(t,q)
        result,_,_=infer(t,v['subpixel'][0],m,11,True,scorer=scorer)
        values.append(time.process_time()-start)
        with np.load(R/'pred_11'/(row['id']+'.npz')) as data:
            j=json.loads((R/'pred_11/methods.json').read_text()).index(name)
            assert np.max(abs(result[name][0]-data['scores'][j]))<1e-6
    return dict(method=name,n=len(values),median_cpu_ms=np.median(values)*1000,peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=='darwin' else 1024))
if __name__=='__main__':
    if len(sys.argv)>1:print(json.dumps(bench(sys.argv[1])))
    else:
        save('method_benchmark',[json.loads(subprocess.check_output([sys.executable,__file__,s])) for s in ('M4','M5','B3_A','M1_A')])
        decomposition()
