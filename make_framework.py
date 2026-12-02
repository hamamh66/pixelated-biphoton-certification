"""Generate the vector framework overview. Requires ReportLab; no model simulation."""
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from xml.sax.saxutils import escape
import sys
out=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'Figures'
out.mkdir(parents=True,exist_ok=True)
W,H=720,415
c=canvas.Canvas(str(out/'fig_framework.pdf'),pagesize=(W,H))
c.setTitle('Detector-limited certification: framework overview')
svg=[]
def rect(x,y,w,h,fill,stroke='#30465a',dashed=False):
 c.setFillColor(HexColor(fill));c.setStrokeColor(HexColor(stroke));c.setLineWidth(1.2)
 c.setDash(5,3) if dashed else c.setDash()
 c.roundRect(x,y,w,h,8,fill=1,stroke=1);c.setDash()
 svg.append(f'<rect x="{x}" y="{H-y-h}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.2"'+(' stroke-dasharray="5 3"' if dashed else '')+'/>')
def txt(x,y,text,size=14,bold=False,color='#17324d'):
 c.setFillColor(HexColor(color));c.setFont('Helvetica-Bold' if bold else 'Helvetica',size);c.drawCentredString(x,y,text)
 svg.append(f'<text x="{x}" y="{H-y}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="{size}" font-weight="'+('bold' if bold else 'normal')+f'" fill="{color}">{escape(text)}</text>')
def line(points,arrow=False,dashed=False):
 c.setStrokeColor(HexColor('#30465a'));c.setLineWidth(1.5);c.setDash(5,3) if dashed else c.setDash()
 p=c.beginPath();p.moveTo(*points[0])
 for xy in points[1:]:p.lineTo(*xy)
 c.drawPath(p);c.setDash()
 coords=' '.join(f'{x},{H-y}' for x,y in points)
 svg.append(f'<polyline points="{coords}" fill="none" stroke="#30465a" stroke-width="1.5"'+(' stroke-dasharray="5 3"' if dashed else '')+'/>')
 if arrow:
  import math
  x,y=points[-1];px,py=points[-2];a=math.atan2(y-py,x-px)
  verts=[(x,y),(x-8*math.cos(a)+4*math.sin(a),y-8*math.sin(a)-4*math.cos(a)),(x-8*math.cos(a)-4*math.sin(a),y-8*math.sin(a)+4*math.cos(a))]
  p=c.beginPath();p.moveTo(*verts[0]);p.lineTo(*verts[1]);p.lineTo(*verts[2]);p.close();c.setFillColor(HexColor('#30465a'));c.drawPath(p,fill=1,stroke=0)
  svg.append('<polygon points="'+' '.join(f'{vx},{H-vy}' for vx,vy in verts)+'" fill="#30465a"/>')
for x,title,rows in [(18,'Spatial biphoton state',['Signal and idler arms','Pure or dephased source']),(256,'Optical detector family',['Planes, pixels, aperture','Includes no-click outcome']),(494,'Measurement map',['Effects determine probabilities','State maps to record'])]:
 rect(x,315,208,88,'#eaf1f7');txt(x+104,379,title,15,True)
 for j,t in enumerate(rows):txt(x+104,355-20*j,t,13.5)
line([(226,359),(256,359)],True);line([(464,359),(494,359)],True)
line([(598,315),(598,282),(122,282)])
for x,title,rows in [(18,'Identifiability',['Rank and null space','Which state parameters','can the family resolve?']),(256,'Conditioning',['Nonzero singular values','How stable is inversion','on the resolved subspace?']),(494,'Certification',['States compatible with record','Minimum negativity','Validated dual lower bound'])]:
 line([(x+104,282),(x+104,250)],True)
 rect(x,117,208,133,'#ffffff');txt(x+104,224,title,16,True)
 for j,t in enumerate(rows):txt(x+104,196-23*j,t,13.5)
rect(18,18,684,65,'#f5f2e8',dashed=True)
txt(360,58,'Declared admissible state space: N modes per arm',15,True)
txt(360,35,'Support assumptions must be tested when interpreting a certificate.',14)
line([(598,83),(598,117)],True,True)
c.save()
(out/'fig_framework.svg').write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="720" height="415" viewBox="0 0 720 415">'+''.join(svg)+'</svg>')
print(out/'fig_framework.pdf')
