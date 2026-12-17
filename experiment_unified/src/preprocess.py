"""No label or annotation inputs. Candidate ID = row*56 + column."""
import hashlib,json
from pathlib import Path
from PIL import Image
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
cfg=json.loads((ROOT/'protocol/config.yaml').read_text())
def sha(data):
    return hashlib.sha256(data).hexdigest()
def digest(x):
    return sha(json.dumps(x,sort_keys=True,separators=(',',':')).encode())
def decode(path):
    with Image.open(path) as im:
        if im.size!=(640,640) or im.mode not in ('RGB','L'): raise ValueError(path)
        return np.array(im.convert('L')), im.mode
def p0(a,b):
    if any(z.shape!=(640,640) or z.dtype!=np.uint8 for z in (a,b)): raise ValueError('input')
    return a.astype('float32')/255,b.astype('float32')/255,np.ones(a.shape,bool),digest(cfg['P0'])
def template(root,record,allow):
    i=record['id']
    if i not in allow or record!=allow[i] or not record['template'].endswith('/'+i+'_temp.jpg'):
        raise PermissionError(i)
    f=(root/record['template']).resolve()
    if not f.is_relative_to(root.resolve()) or sha(f.read_bytes())!=record['raw_sha']: raise PermissionError(i)
    return decode(f)[0]
def fixed():
    y,x=np.indices((56,56))
    return (17+11*np.c_[x.ravel(),y.ravel()]).astype('<i2')
def centers(x,y):
    # P0 float32 images. Integer phase vote is only a locator.
    v=(x>=128/255)!=(y>=128/255)
    a=sum(v[11+i:627+i,11+j:627+j].astype(np.int16) for i in range(3) for j in range(3))
    g=a.reshape(56,11,56,11).transpose(0,2,1,3).reshape(-1,121)
    dy,dx=np.divmod(np.arange(121),11)
    off=(200*g-(dx-5)**2-(dy-5)**2).argmax(1)
    return (fixed()+np.c_[dx[off]-5,dy[off]-5]).astype('<i2')
def whitelist(kind):
    import csv
    if kind not in ('fit','cal'): raise PermissionError(kind)
    with (ROOT/'protocol'/f'{kind}_only.csv').open() as f:
        return {r['id']:r for r in csv.DictReader(f)}
def candidates(x,y):
    if cfg['C']['main']!='fixed_center': raise RuntimeError('new lock required')
    return fixed()
