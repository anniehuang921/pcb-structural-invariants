"""Data-equivalent vector plots from the archived budget grid, without images."""
import csv
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

base=Path(__file__).resolve().parent
with (base/'rc7_fusion/results/curves.csv').open() as f:
    rows=list(csv.DictReader(f))
for file,methods in [('Fig4',['S13','S11','A3','Max','Med','Min','Joint']),('FigS4',['A2','A6a','A6b','A6c'])]:
    pdf=Canvas(str(base/(file+'.pdf')),pagesize=(580,270),invariant=1)
    pdf.setFont('Helvetica',10)
    pdf.drawString(12,252,'Box recall (%)')
    for panel,budget in enumerate([.5,2]):
        x=39+286*panel
        for j in range(5):
            y=47+46*j
            pdf.setStrokeColor(HexColor('#cdd4de'));pdf.line(x,y,x+235,y)
            pdf.drawRightString(x-6,y-3,str(20*j))
        for j in range(6):pdf.drawCentredString(x+j*47,33,'%g'%(budget*j/5))
        pdf.drawCentredString(x+117,15,'Allowed false positives per image')
        for n,m in enumerate(methods):
            color=HexColor(['#022b45','#84609f','#1c8770','#dd792e','#c32650','#3e78ca','#74613d'][n])
            pdf.setStrokeColor(color);pdf.setDash([4,2] if n%2 else [])
            if panel==0:
                k=103+n*66
                pdf.line(k,255,k+16,255);pdf.drawString(k+19,252,m)
            p=pdf.beginPath()
            points=[(x+235*float(r['budget'])/budget,47+230*float(r['recall'])) for r in rows if r['method']==m and float(r['budget'])<=budget]
            assert len(points)==int(100*budget)+1
            p.moveTo(*points[0])
            for q in points[1:]:p.lineTo(*q)
            pdf.drawPath(p)
        pdf.setDash([])
    pdf.save()
