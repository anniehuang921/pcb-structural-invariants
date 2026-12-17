from pathlib import Path
s=Path('../dense/assess.py').read_text()
s=s[:s.index(" if job=='s1'")]+""" from fusion import names as methods
 normal=json.loads((R/'normal.json').read_text())
"""+s[s.index(" folder=R/job;dst"):]
s=s[:s.index(' for n in methods+')]+""" for n in methods:
"""+s[s.index('    rows=data(role'):]
Path('assess7.py').write_text(s)
s=Path('../dense/summarize.py').read_text().replace('from assess import *','from assess7 import *')
s=s[:s.index(' for n,m in [(')]+''' for n,m in [(k,j) for k in ['Max','Med','Min','Joint','A3'] for j in ['A3','S13','S11'] if k!=j]:
'''+s[s.index("    for op in ['curve','normal','valGT']:",s.index(' for n,m in [(')):]
s=s[:s.index("if __name__")]+"""if __name__=='__main__':
 from fusion import names
 sumrun([('f',names)])
"""
Path('summary7.py').write_text(s)
