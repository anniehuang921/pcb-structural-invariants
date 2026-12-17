from stage2 import *
from overlap import compile_model,allmaps
from evaluate import normal_threshold
def qa():
 check()
 for index,(meta,x,y) in enumerate(stream()):
    if index==5:break
    rng=np.random.default_rng(index)
    assert np.array_equal(list(maps(x,y,load(),{},True))[1],list(maps(x,y,load(),{},False))[1])
    a=ssim(x,y)
    for i,j in rng.integers(0,616,(60,2)):
        f,g=[z[i+9:i+16,j+9:j+16].astype(float) for z in [x,y]]
        u,v=f.mean(),g.mean()
        z=1-(2*u*v+.01**2)*(2*np.mean((f-u)*(g-v))+.03**2)/((u*u+v*v+.01**2)*(f.var()+g.var()+.03**2))
        assert abs(a[i,j]-z)<1e-10
    t=[];top=np.array([])
    for i in range(50):
        u=rng.integers(0,100,(42,42)).astype(float);t.append(u.ravel()[nms(u)]);top=update(top,u,26)
    assert normal_threshold(t)==np.nextafter(top.min(),np.inf)
 print('median, SSIM: 300 local windows, truncated quantile: pass')
 for op in ['validation','test']:
    a=read(R/'s1'/op/'cases.csv');b=read(R/'o'/op/'cases.csv')
    assert [(k['id'],k['op'],k['tp'],k['fp']) for k in a if k['method']=='A2']==[(k['id'],k['op'],k['tp'],k['fp']) for k in b if k['method']=='O4']
 print('O4 vs A2 same TP and FP per image')
if __name__=='__main__':qa()
