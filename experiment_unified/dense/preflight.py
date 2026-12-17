from core import *
import subprocess
def verify():
 assert sha(Path('../protocol/manifest.csv').read_bytes())==cfg['manifest']
 for f in ['fit','cal']:
    p=Path('../protocol/'+f+'_only.csv')
    assert sha(p.read_bytes())=={'fit':'df444475a726fbdc3f983a9d75f5b090a5f2249bdc9feb03b273b2d168f6b2c3','cal':'bb7af1efe03a79b9ce26f1a8e5a1ca7bed1c75b930513666dbbe1fa6c994fbe9'}[f],f
 assert len(read('inference.csv'))==461
 assert not set(whitelist('fit'))&set(whitelist('cal'))
 assert not set(whitelist('fit'))&{r['id'] for r in read('inference.csv')}
 print('allow lists OK')
if __name__=='__main__':verify()
