"""Report pre-registered diagnostics and template duplication sensitivity."""
import numpy as np
from PIL import Image
from run_saab import OUT,read,save,pcb
from model import projected
rows=read(OUT/'manifest.csv')
small=lambda a:np.array(Image.fromarray(a).resize((32,32),Image.Resampling.BOX),float)
ref=[r for r in rows if r['role']!='extra']
thumb=np.array([small(pcb.read(r['template'])) for r in ref])
out=[]
for r in rows:
    if r['role']!='extra':continue
    dist=np.abs(thumb-small(pcb.read(r['template']))).mean((1,2));j=dist.argmin()
    out.append(dict(id=r['id'],nearest_id=ref[j]['id'],nearest_role=ref[j]['role'],mae=dist[j]))
save('template_audit',out)
W=np.load(OUT/'model.npz')['W'];rr=[]
for d in (121,64,32):
    energy=(W[:d]**2).sum(0)
    rr.append(dict(d=d,min=energy.min(),mean=energy.mean(),max=energy.max()))
save('impulse',rr)
