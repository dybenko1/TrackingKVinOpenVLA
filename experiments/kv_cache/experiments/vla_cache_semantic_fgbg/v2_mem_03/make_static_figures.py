#!/usr/bin/env python3
"""Dependency-free SVG figures for MEM-03B and MEM-03D summaries."""
import argparse,csv,collections
from pathlib import Path

COLORS={'1x1':'#2878b5','1x2':'#f28e2b','1x4':'#59a14f','2x2':'#e15759','4x4':'#af7aa1','adaptive':'#4e79a7'}
def esc(x):return str(x).replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')
def line(x1,y1,x2,y2,color='#333',w=1):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}"/>'
def text(x,y,s,size=14,anchor='middle',fill='#222'):return f'<text x="{x}" y="{y}" font-family="Arial,sans-serif" font-size="{size}" text-anchor="{anchor}" fill="{fill}">{esc(s)}</text>'
def svg_start(w,h,title,subtitle):return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">','<rect width="100%" height="100%" fill="white"/>',text(w/2,32,title,22),text(w/2,56,subtitle,13,fill='#555')]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args();out=a.root/'figures_mem03';out.mkdir(parents=True,exist_ok=True)
 # B: S=1 calibration/assessment tradeoff.
 src=a.root/'grouping_episode.csv';rows=list(csv.DictReader(src.open()));colors=[]
 data={}
 for part in ('calibration','assessment'):
  for g in COLORS:
   rr=[r for r in rows if r['partition']==part and r['threshold']=='1' and r['grouping']==g];d=sum(int(r['pairs']) for r in rr)
   data[part,g]=(sum(int(r['units']) for r in rr)/d,sum(int(r['fully_static_patches']) for r in rr)/d,sum(int(r['stable_invalidated']) for r in rr)/d)
 w,h=1050,700;s=svg_start(w,h,'MEM-03B: granularity trade-off at S=1','Points report mean units and fully static patch coverage per known transition pair; text gives stable members invalidated per pair.')
 x0,y0,x1,y1=120,570,920,110;maxx=270;maxy=140
 s += [line(x0,y0,x1,y0),line(x0,y0,x0,y1)]
 for v in range(0,271,30):
  x=x0+(x1-x0)*v/maxx;s.append(line(x,y0,x,y1,'#e5e5e5'));s.append(text(x,y0+24,str(v),12))
 for v in range(0,141,20):
  y=y0-(y0-y1)*v/maxy;s.append(line(x0,y,x1,y,'#e5e5e5'));s.append(text(x0-14,y+4,str(v),12,'end'))
 s += [text((x0+x1)/2,635,'Management units per pair (lower uses fewer logical units)',15),f'<text transform="translate(30 340) rotate(-90)" font-family="Arial" font-size="15" text-anchor="middle">Fully static patch coverage per pair (higher)</text>']
 for part,shape in [('calibration','circle'),('assessment','rect')]:
  for g,color in COLORS.items():
   units,static,coll=data[part,g];x=x0+(x1-x0)*units/maxx;y=y0-(y0-y1)*static/maxy
   if shape=='circle':s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8" fill="{color}" stroke="#222"/>')
   else:s.append(f'<rect x="{x-7:.1f}" y="{y-7:.1f}" width="14" height="14" fill="{color}" stroke="#222"/>')
   s.append(text(x+20,y-10,f'{g}: {coll:.1f}',11,'start'))
 for i,(g,c) in enumerate(COLORS.items()):
  x=150+(i%3)*230;y=665+(i//3)*20;s.append(f'<rect x="{x}" y="{y-12}" width="12" height="12" fill="{c}"/>');s.append(text(x+18,y,g,12,'start'))
 s.append(f'<circle cx="850" cy="650" r="7" fill="#777" stroke="#222"/>');s.append(text(865,654,'Calibration',12,'start'));s.append('<rect x="940" y="643" width="14" height="14" fill="#777" stroke="#222"/>');s.append(text(960,654,'Assessment',12,'start'));s.append('</svg>');(out/'mem03b_granularity_tradeoff.svg').write_text('\n'.join(s))
 # D: pooled calibration/assessment exposure and omitted-row differences for combined recycling.
 p=a.root/'mem03d_corrected'/'mem03d_relevance_exposure.csv';group=collections.defaultdict(list)
 with p.open() as f:
  for r in csv.DictReader(f):
   if r['mechanism']=='combined':group[(r['partition'],int(r['interval']))].append(r)
 w,h=1050,700;s=svg_start(w,h,'MEM-03D: recycling interval trade-off','Combined relevance and schedule recycling; frozen-input counterfactual. Left: mean missed eligible relevance patches/decision. Right: Δ omitted patch-layer rows/decision versus V2.')
 panels=[(110,570,470,150,'Missed eligible relevance patches / decision'),(590,570,950,150,'Change in omitted patch-layer rows / decision')]
 for x0,y0,x1,y1,title in panels:
  s += [line(x0,y0,x1,y0),line(x0,y0,x0,y1),text((x0+x1)/2,115,title,14)]
  for i,n in enumerate((1,2,3,5,10)):
   x=x0+(x1-x0)*i/4;s.append(line(x,y0,x,y1,'#e7e7e7'));s.append(text(x,y0+22,str(n),12))
  s.append(text((x0+x1)/2,625,'Refresh interval N',13))
 for part,color,shape in [('calibration','#2878b5','circle'),('assessment','#e15759','rect')]:
  xs=(1,2,3,5,10); vals=[]
  for n in xs:
   rr=group[(part,n)]; vals.append((sum(int(r['missed_eligible']) for r in rr)/len(rr),sum(int(r['counterfactual_total_omitted'])-int(r['baseline_total_omitted']) for r in rr)/len(rr)))
  # fixed y ranges: missed [0,2.5], row delta [-50,5]
  coords=[]
  for i,(miss,delta) in enumerate(vals):
   x=110+(470-110)*i/4;y=570-(570-150)*miss/2.5;coords.append((x,y))
   if shape=='circle':s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{color}"/>')
   else:s.append(f'<rect x="{x-6:.1f}" y="{y-6:.1f}" width="12" height="12" fill="{color}"/>')
   x2=590+(950-590)*i/4;y2=570-(570-150)*(delta+50)/55
   if shape=='circle':s.append(f'<circle cx="{x2:.1f}" cy="{y2:.1f}" r="7" fill="{color}"/>')
   else:s.append(f'<rect x="{x2-6:.1f}" y="{y2-6:.1f}" width="12" height="12" fill="{color}"/>')
  s.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in coords)}" fill="none" stroke="{color}" stroke-width="2"/>')
 s += [text(90,574,'0',11,'end'),text(90,154,'2.5',11,'end'),text(570,574,'-50',11,'end'),text(570,154,'+5',11,'end'),f'<circle cx="380" cy="665" r="7" fill="#2878b5"/>',text(395,669,'Calibration',12,'start'),'<rect x="500" y="659" width="12" height="12" fill="#e15759"/>',text(520,669,'Assessment',12,'start'),text(525,690,'These offline measurements are not attention latency or KV safety.',12,fill='#555'),'</svg>']
 (out/'mem03d_recycling_tradeoff.svg').write_text('\n'.join(s))
 print(out/'mem03b_granularity_tradeoff.svg');print(out/'mem03d_recycling_tradeoff.svg')
if __name__=='__main__':main()
