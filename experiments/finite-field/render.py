"""Typeset the English draft without pandoc. Run pdflatex twice on the output."""
from pathlib import Path
import re
def tex(s):
    def paragraph(v):
        v=v.replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('#',r'\#')
        return re.sub(r'\*\*(.+?)\*\*',r'\\textbf{\1}',re.sub(r'(?<!\*)\*([^*]+?)\*(?!\*)',r'\\emph{\1}',v))
    return ''.join(v if i%2 else paragraph(v) for i,v in enumerate(re.split(r'(\$\$.*?\$\$|\$[^$]*\$)',s)))
src=Path('manuscript.md').read_text().split('---',2)[2].strip().splitlines()
doc=[r'\documentclass[11pt]{article}',r'\usepackage[margin=24mm]{geometry}\usepackage{amsmath,amssymb,graphicx,booktabs,url,microtype}',r'\title{Finite-field syndrome intersection for PCB defect localization}\author{Mini-thesis working draft}\date{8 December 2026}\begin{document}\maketitle']
table=False
for s in src:
    if s.startswith('|'):
        cells=s.strip('|').split('|')
        if not table:
            table=True;doc.append(r'\begin{center}\small\begin{tabular}{l'+'r'*(len(cells)-1)+r'}\toprule')
        if all(set(x.strip())<=set('-:') for x in cells): doc.append(r'\midrule')
        else:doc.append(' & '.join(tex(v.strip()) for v in cells)+r' \\')
        continue
    if table:doc.append(r'\bottomrule\end{tabular}\end{center}');table=False
    if s.startswith('## '):doc.append(r'\section*{'+tex(s[3:])+'}')
    elif s.startswith('### '):doc.append(r'\subsection*{'+tex(s[4:])+'}')
    elif s.startswith('!['):doc.append(r'\begin{center}\includegraphics[width=\linewidth]{results/failure_counts.png}\end{center}')
    elif s.startswith('* '):doc.append(r'\par\noindent$\bullet$ '+tex(s[2:]))
    else:doc.append(tex(s))
Path('Finite_Field_POC.tex').write_text('\n'.join(doc+[r'\end{document}']))
