from extra import *
from collections import Counter
def main():
    hashes={};roles={};thumb=[];prior=read(OLD/'results/split_audit.csv')
    for r,old in zip(manifest,prior,strict=True):
        assert r['id']==old['id'] and r['group']==old['group'] and r['role']==old['role']
        roles.setdefault(r['group'],set()).add(r['role'])
        for keyname in (['template'] if r['role']=='fit' else ['template','image']):
            a=image(r,keyname);digest=hashlib.sha256(a.tobytes()).hexdigest()
            if keyname=='template':assert digest==old['sha256']
            assert hashes.get(digest,r['role'])==r['role'];hashes[digest]=r['role']
            from PIL import Image
            thumb.append((r['role'],np.array(Image.fromarray(a).resize((32,32),Image.Resampling.BOX))>=128))
    assert all(len(v)==1 for v in roles.values())
    near=sum(np.count_nonzero(a!=b)<=20 for j,(role,a) in enumerate(thumb) for other,b in thumb[:j] if other!=role)
    assert not near
    eq=[];m=load(11);arr=np.load(OLD/'results/synthetic_test.npz')['images'];x,n,e,y=[crop(a,11) for a in arr];xy=np.zeros((len(y),2))
    z=y@m['U'].T+m['b'];std=m['globalbase_W'];c=m['globalbase_c']
    # Single gate with pi=1 explicitly evaluated in feature space.
    one=(z-(np.ones((len(z),1))*(z@std+c)))@m['U'];compiled=evaluate_patch(m,x,y,xy,['globalbase'])['globalbase'];assert abs(one-compiled).max()<1e-7
    train_ids=np.load(OLD/'results/synthetic_fit.npz')['images'];train_meta=read(OLD/'results/synthetic_fit.csv')
    for lab in ('point','hole','break','notch','bridge'):
        ind=np.array([r['shape']==lab for r in train_meta]);cnt=(crop(train_ids[3][ind],11)!=crop(train_ids[1][ind],11)).sum(1)
        eq.append(dict(shape=lab,n=ind.sum(),changed=(cnt>0).sum(),median_actual_px=np.median(cnt)))
    save('edits',eq)
    norms=[];g=gate(x);signal=y-n;mask=signal!=0
    for name in SINGLE:
        if name=='distance':continue
        pn=evaluate_patch(m,x,n,xy,[name])[name];py=evaluate_patch(m,x,y,xy,[name])[name]
        d=py-pn
        for j in range(4):
            ix=(g==j)&mask.any(1)
            if not ix.any():continue
            norms.append(dict(method=name,gate=j,n=ix.sum(),residual_signal_fraction=np.sum(signal[ix]*d[ix])/np.sum(signal[ix]**2),normal_rms=np.mean(pn[ix]**2)**.5,defect_increment_rms=np.mean(d[ix]**2)**.5))
    save('retention',norms)
    v=read(R/'cases.csv');old=read(OLD/'results/real_cases_11.csv')
    expected={r['id']:r['matched'] for r in old if r['method']=='M1_A' and r['op']=='froc0.5'}
    assert expected=={r['id']:r['matched'] for r in v if r['method']=='M0' and r['op']=='froc05'}
    reg={r['id']:r for r in read(R/'registration.csv') if r['role']=='test'}
    quality=[]
    for name in ('M0','M1c','M2b','M2c','multi_globalbase'):
        for level in ('post<=1','post>1','no_anchors','accepted','no_correction'):
            def keep(r):
                if level=='no_anchors':return not r['after_p90']
                if level=='accepted':return r['accepted']=='1'
                if level=='no_correction':return r['accepted']=='0'
                return bool(r['after_p90']) and ((float(r['after_p90'])<=1)==(level=='post<=1'))
            a=[r for r in v if r['method']==name and r['op']=='locked' and keep(reg[r['id']])]
            quality.append(dict(method=name,subset=level,n=len(a),hits=sum(int(r['hits']) for r in a),gt=sum(int(r['gt']) for r in a),fp=sum(int(r['alerts'])-int(r['hits']) for r in a)))
    save('registration_strata',quality)
    # Gauge how often any nonlinear map actually changes a channel.
    activ=[]
    for lab in ('M1a','M1b','M1c','pixNL'):
        zz=y if lab=='pixNL' else z;dv=phi(zz,m,lab)-zz
        activ.append(dict(method=lab,changed_fraction=np.mean(abs(dv)>1e-7),mean_abs_delta=abs(dv).mean()))
    save('activation',activ)
    (R/'audit.json').write_text(json.dumps(dict(groups=len(roles),files=len(thumb),cross_near=int(near),cross_exact=0,one_gate_max=float(abs(one-compiled).max()),same_92_boxes=True)))
if __name__=='__main__':main()
