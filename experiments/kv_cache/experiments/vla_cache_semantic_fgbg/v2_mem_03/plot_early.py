#!/usr/bin/env python3
"""Dependency-free SVG plots for corrected MEM-03C summaries."""
import argparse,csv
from collections import defaultdict
from pathlib import Path
import numpy as np

COLORS={'V2':'#303030','KEEP_A':'#4e79a7','B0':'#76b7b2','B25':'#59a14f','B50':'#f28e2b','B75':'#e15759','B100':'#af7aa1'}
def esc(x):return str(x).replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')
def txt(x,y,s,size=13,anchor='middle',color='#222'):return f'<text x="{x}" y="{y}" font-family="Arial,sans-serif" font-size="{size}" text-anchor="{anchor}" fill="{color}">{esc(s)}</text>'
def line(x1,y1,x2,y2,color='#ddd',width=1):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>'
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--summary-dir',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 rows=read(a.summary_dir/'mem03c_per_layer_row_counts.csv');policies=['KEEP_A','B0','B25','B50','B75','B100'];w,h=1280,760;s=['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="760" viewBox="0 0 1280 760">','<rect width="100%" height="100%" fill="white"/>',txt(640,32,'MEM-03C: additional hidden-state rows omitted by early-layer admission',22),txt(640,55,'Frozen-input counterfactual. Equal KEEP-A counts mean membership changed without additional transformer-row savings.',13,color='#555')]
 for idx,part in enumerate(('calibration','assessment')):
  x0=95+idx*610;y0=650;x1=x0+535;y1=105; rr=[r for r in rows if r['partition']==part]; mx=max([int(r['hidden_rows_omitted_vs_v2']) for r in rr]+[1]);mx=max(1,((mx+99)//100)*100)
  s.extend([txt((x0+x1)/2,82,part.title(),16),line(x0,y0,x1,y0,'#333'),line(x0,y0,x0,y1,'#333')])
  for layer in range(0,32,4):
   x=x0+(x1-x0)*layer/31;s.append(line(x,y0,x,y1,'#eee'));s.append(txt(x,y0+22,str(layer),11))
  for val in range(0,mx+1,max(1,mx//5)):
   y=y0-(y0-y1)*val/mx;s.append(line(x0,y,x1,y,'#eee'));s.append(txt(x0-9,y+4,str(val),10,'end'))
  s.append(txt((x0+x1)/2,700,'Transformer layer index',13));s.append(f'<text transform="translate({x0-58} 380) rotate(-90)" font-family="Arial" font-size="13" text-anchor="middle">Additional omitted hidden-state rows / partition</text>')
  for pol in policies:
   data=sorted([r for r in rr if r['policy']==pol],key=lambda r:int(r['layer_index'])); pts=[]
   for r in data:
    xx=x0+(x1-x0)*int(r['layer_index'])/31; yy=y0-(y0-y1)*int(r['hidden_rows_omitted_vs_v2'])/mx;pts.append(f'{xx:.1f},{yy:.1f}')
   s.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{COLORS[pol]}" stroke-width="2"/>')
  for j,pol in enumerate(policies):
   x=x0+45+(j%3)*155;y=730+(j//3)*18;s.append(line(x,y-4,x+20,y-4,COLORS[pol],3));s.append(txt(x+25,y,pol,11,'start'))
 s.append('</svg>');(a.out/'mem03c_early_layer_row_opportunity.svg').write_text('\n'.join(s))
 # Task-equal trade-off from exact retained-row episode P95s.
 rows=read(a.summary_dir/'mem03c_task_policy_summary.csv');drift=read(a.summary_dir/'mem03c_episode_drift_quantiles.csv')
 w,h=1050,700;s=['<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="700" viewBox="0 0 1050 700">','<rect width="100%" height="100%" fill="white"/>',txt(525,30,'MEM-03C: additional omitted rows versus retained-row drift',21),txt(525,53,'Task-equal values; per-episode P95 is over all retained layer-patch rows. Frozen-input analysis only.',13,color='#555')]
 x0,y0,x1,y1=125,565,900,110; xs=policies
 points={}
 for part in ('calibration','assessment'):
  points[part]={}
  for p in xs:
   taskrows=[r for r in rows if r['partition']==part and r['policy']==p]
   dx=float(np.mean([float(r['additional_omitted_episode_equal_mean']) for r in taskrows]))
   dr=[r for r in drift if r['partition']==part and r['policy']==p]
   bytask={}
   for r in dr:bytask.setdefault(int(r['task']),[]).append(float(r['source_drift_p95']) if r['source_drift_p95'] not in ('','None') else np.nan)
   dy=float(np.mean([np.nanmean(v) for v in bytask.values()]))
   points[part][p]=(dx,dy)
 xmax=max([x for part in points for x,y in points[part].values()]+[1])*1.1;ymax=max([y for part in points for x,y in points[part].values()]+[1e-6])*1.15
 s.extend([line(x0,y0,x1,y0,'#333'),line(x0,y0,x0,y1,'#333')])
 for i in range(6):
  xv=xmax*i/5;x=x0+(x1-x0)*xv/xmax;s.extend([line(x,y0,x,y1,'#eee'),txt(x,y0+20,f'{xv:.0f}',10)])
  yv=ymax*i/5;y=y0-(y0-y1)*yv/ymax;s.extend([line(x0,y,x1,y,'#eee'),txt(x0-9,y+4,f'{yv:.4f}',10,'end')])
 s.append(txt((x0+x1)/2,620,'Additional omitted hidden-state rows per decision vs V2',13));s.append(f'<text transform="translate(45 340) rotate(-90)" font-family="Arial" font-size="13" text-anchor="middle">Task-equal mean of episode retained-row P95 drift</text>')
 for part,color,shape in [('calibration','#2878b5','circle'),('assessment','#e15759','rect')]:
  for p in xs:
   dx,dy=points[part][p];x=x0+(x1-x0)*dx/xmax;y=y0-(y0-y1)*dy/ymax
   if shape=='circle':s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{color}"/>')
   else:s.append(f'<rect x="{x-6:.1f}" y="{y-6:.1f}" width="12" height="12" fill="{color}"/>')
   s.append(txt(x+8,y-8,p,10,'start',color))
 s.extend([f'<circle cx="400" cy="665" r="7" fill="#2878b5"/>',txt(416,669,'Calibration',12,'start'),'<rect x="530" y="659" width="12" height="12" fill="#e15759"/>',txt(550,669,'Assessment',12,'start'),'</svg>']);(a.out/'mem03c_source_drift_tradeoff.svg').write_text('\n'.join(s))
if __name__=='__main__':main()
