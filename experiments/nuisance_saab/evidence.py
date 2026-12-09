from diagnostics import *
from assess import coordinates,adjacency,ops
def main():
    names=json.loads((R/'pred/names.json').read_text());methods=['B1','B2','B3a','B3b','B3c','B5a']
    real=[];patterns=[];ind=[];health=[];roc=[]
    for r in manifest:
        if r['role']=='fit':continue
        d=np.load(R/'pred'/(r['id']+'.npz'));gt=boxes(r);t=image(r,'template');gy,gx=np.gradient(t.astype(float));edge=(abs(gx)+abs(gy))>40
        for n in methods:
            j=names.index(n);s=d['s'][j];pos=coordinates(d['o'][j],d['shift']);ed=adjacency(pos,gt)
            inside=np.zeros(len(s),bool);inside[list(ed)]=True
            if (~inside).any():
                p=int(np.flatnonzero(~inside)[np.argmax(s[~inside])]);xx,yy=np.rint(pos[p]-d['shift']).astype(int)
                patterns.append(dict(id=r['id'],role=r['role'],method=n,x=xx,y=yy,score=s[p],edge_fraction=edge[yy-5:yy+6,xx-5:xx+6].mean()))
            for label,vals in [('candidate_in_box',s[inside]),('outside_box_proxy',s[~inside])]:
                if len(vals):real.append(dict(id=r['id'],role=r['role'],method=n,kind=label,n=len(vals),q50=np.median(vals),q95=np.quantile(vals,.95),max=vals.max()))
    save('real_score_distributions',real);save('highest_outside_box',patterns)
    samples=read(R/'synthetic_cases.csv')
    for n in methods:
        vals=[r for r in samples if r['role']=='test' and int(r['changed_in_7']) and r['method']==n]
        a=np.array([float(r['joint']) for r in vals]);b=np.array([float(r['normal']) for r in vals])
        thr=np.sort(np.unique(np.r_[a,b]))[::-1];f=(b[:,None]>=thr).mean(0);tp=(a[:,None]>=thr).mean(0)
        roc.append(dict(method=n,observed_test_recall_at_fpr_01=max([0,*tp[f<=.01]]),paired_score_increases=np.mean(a>b),ties=np.mean(a==b)))
    save('synthetic_fpr',roc)
    m,cal=load();arr=np.load(OLD/'results/synthetic_validation.npz')['images'][1];meta=read(OLD/'results/synthetic_validation.csv');groups={r['id']:r['group'] for r in manifest}
    for w in S:
        old=np.load(OLD/f'results/model_{w}.npz');q=crop(arr,w);z=q@old['U'].T+old['b'];r=z-z@old['saabA']-old['saabAc'];sd=r.std(0,ddof=1)
        for label,keep in [('all',np.ones(len(r),bool)),('omit_top_1pct_energy',np.linalg.norm(r,axis=1)<=np.quantile(np.linalg.norm(r,axis=1),.99))]+[(g,np.array([groups[v['id']]==g for v in meta])) for g in sorted({groups[v['id']] for v in meta})]:
            rat=np.maximum(1,r[keep].std(0,ddof=1))/np.maximum(1,sd)
            health.append(dict(w=w,subset=label,patches=sum(keep),sd_ratio_p10=np.quantile(rat,.1),median=np.median(rat),p90=np.quantile(rat,.9),channels_sd_lt1=sum(sd<1)))
    save('calibration_sensitivity',health)
if __name__=='__main__':main()
