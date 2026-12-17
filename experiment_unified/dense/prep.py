from core import *
rows=read('../protocol/manifest.csv');assert sha(Path('../protocol/manifest.csv').read_bytes())==cfg['manifest']
write('inference.csv',[{k:r[k] for k in ['id','template','query','template_hash','query_hash','role','group']} for r in rows if r['role'] in ('validation','test')])
