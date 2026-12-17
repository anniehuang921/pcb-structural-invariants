from stage2 import *
from infer import pair
from overlap import compile_model,allmaps
train=True;reads=[]
def guard(evt,args):
 if evt!='open' or not isinstance(args[0],(str,bytes)):return
 name=os.fsdecode(args[0])
 if name.endswith(('.txt','manifest.csv','gt.csv','cases.csv')) or (train and name.endswith('_test.jpg')):
    raise PermissionError(name)
 if name.endswith('.jpg'):reads.append(name)
sys.addaudithook(guard)
for forbidden in ['label.txt','x_test.jpg','../protocol/manifest.csv']:
 try:open(forbidden)
 except PermissionError:continue
 raise AssertionError
train_data(5);r,x,y=next(stream());list(maps(x,y,load(),{},True));list(allmaps(y,compile_model()))
multi(x,y,setup()[0],{});assert all(k.endswith('_temp.jpg') for k in reads)
print('guarded fit/cal smoke',len(reads),'template file accesses')
train=False
for row in [read('inference.csv')[0],read('inference.csv')[-1]]:
 x,y=pair(row);a=list(maps(x,y,load(),{},True))+multi(x,y,setup()[0],{})
 for n,z in zip(names+nn,a):
    saved=H/f"{n}_{row['id']}.npy"
    if saved.exists():assert np.array_equal(z,np.load(saved))
 print(row['id'],'no GT, replay',len(a),'maps')
