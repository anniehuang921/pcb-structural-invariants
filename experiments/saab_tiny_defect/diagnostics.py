import resource,sys,time,subprocess
from data import *
from inference import infer
from restoration import crop,scores
def bench(w):
    m=dict(np.load(R/f'model_{w}.npz'));r=next(r for r in manifest if r['role']=='test')
    t=image(r,'template');y=image(r,'image');_,v=registration(t,y)
    samples=[]
    for _ in range(4):
        tick=time.process_time();_,_,feat=infer(t,v['subpixel'][0],m,w,True);samples.append(time.process_time()-tick)
    return dict(w=w,methods='B0/M4/M5 and center variants',median_score_cpu_ms=np.median(samples[1:])*1000,peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=='darwin' else 1024),dense_feature_MiB=feat/1048576,model_bytes=(R/f'model_{w}.npz').stat().st_size)
def main():
    save('scale_benchmark',[json.loads(subprocess.check_output([sys.executable,__file__,str(w)])) for w in cfg['scales']])
    records=[];seen={};thumb=[];roles=[];files=[]
    for r in manifest:
        for key in (('template',) if r['role']=='fit' else ('template','image')):
            im=image(r,key);digest=hashlib.sha256(im.tobytes()).hexdigest()
            if digest in seen and seen[digest]!=r['role']:raise ValueError(r['id'])
            seen[digest]=r['role'];roles.append(r['role']);files.append(r[key])
            thumb.append(np.array(Image.fromarray(im).resize((32,32),Image.Resampling.BOX))>=128)
    for j,b in enumerate(thumb):
        for i in range(j):
            if roles[i]!=roles[j] and np.count_nonzero(thumb[i]!=b)<=20:records.append(dict(a=files[i],b=files[j],different_cells=np.count_nonzero(thumb[i]!=b)))
    save('near_pairs',records)
    (R/'leakage.json').write_text(json.dumps(dict(files=len(files),cross_exact=0,cross_approx=len(records))))
    tbl=list(csv.DictReader((R/'synthetic_case_scores.csv').open()));meta=list(csv.DictReader((R/'synthetic_test.csv').open()))
    rows=[]
    for method in dict.fromkeys(r['method'] for r in tbl):
        entries=[r for r in tbl if r['method']==method]
        for group in ('all','unseen_shape','unseen_amplitude_position'):
            subset=[r for r in entries if group=='all' or (meta[int(r['sample'])]['shape'] in ('cross','diamond') if group=='unseen_shape' else meta[int(r['sample'])]['challenge']=='1')]
            a=np.array([float(r['score']) for r in subset]);b=np.array([float(r['normal']) for r in subset])
            tau=np.sort(b)[-(int(.01*len(b))+1)]
            from synth_eval import rankmetrics
            auc,ap=rankmetrics(a,b)
            rows.append(dict(method=method,group=group,n=len(a),roc_auc=auc,ap=ap,retrospective_FPR=(b>tau).mean(),recall_at_fpr01=(a>tau).mean()))
    save('fixed_fpr',rows)
if __name__=='__main__':
    if len(sys.argv)>1:print(json.dumps(bench(int(sys.argv[1]))))
    else:main()
