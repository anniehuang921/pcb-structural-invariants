from stage1 import *
def verify():
 for role in ['validation','test']:
    base=R/'s1'/role;tt=read(base/'timing.csv');print(role,len(tt),max(float(r['delta']) for r in tt),sum(r['identical_nms']=='True' for r in tt))
    assert len(tt)==(227 if role=='validation' else 234)
    mm=read(base/'metrics.csv')
    for a,b in zip(*[[r for r in mm if r['method']==n] for n in ['A1','A2']]):
        assert all(a[k]==b[k] for k in ('op','tp','fp')),(a,b)
    cc=read(base/'cases.csv');v=lambda n:[(r['id'],r['op'],r['tp'],r['fp']) for r in cc if r['method']==n]
    assert v('A1')==v('A2')
    assert all(r['top5_same']=='True' for r in tt)
    for k in ('A1','A2'):
        print(k,[(r['op'],r['tp'],r['fp'])for r in mm if r['method']==k])
    a,b=[np.load(base/(n+'_curve.npz')) for n in ['A1','A2']]
    print('distinct points',len(a['tp']),len(b['tp']))
    print('same alarm sequence?', all(np.array_equal(np.load(base/(r['id']+'.npz'))['A1i'],np.load(base/(r['id']+'.npz'))['A2i'])for r in tt))
 print('gate passed')
if __name__=='__main__':verify()
