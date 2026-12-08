from pathlib import Path
import sys,csv,json
import numpy as np
D=Path(__file__).resolve().parent;OLD=D.parent/'saab_tiny_defect';R=D/'results';sys.path.insert(0,str(OLD))
from data import manifest,image,registration,boxes,perturb
from restoration import crop,ridge
from evaluation import coordinates,adjacency,matching,add
def save(name,rows):
    with (R/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def read(p):return list(csv.DictReader(Path(p).open()))
def check():
    from inference import infer
    m=dict(np.load(OLD/'results/model_11.npz'))
    def one(m,x,y,*args):
        z=y@m['U'].T+m['b']
        return {'base':(z-z@m['saabA']-m['saabAc'])@m['U']}
    j=json.loads((OLD/'results/pred_11/methods.json').read_text()).index('M1_A')
    rows=[]
    for r in manifest:
        if r['role']!='test':continue
        t=image(r,'template');_,v=registration(t,image(r,'image'));out,_,_=infer(t,v['subpixel'][0],m,11,True,scorer=one)
        with np.load(OLD/'results/pred_11'/(r['id']+'.npz')) as old:
            err=np.max(abs(out['base'][0]-old['scores'][j]))
            assert err<1e-7 and np.array_equal(out['base'][1],old['offsets'][j])
        rows.append(dict(id=r['id'],max_error=err,identical_peaks=3136))
    save('baseline',rows)
if __name__=='__main__':check()
