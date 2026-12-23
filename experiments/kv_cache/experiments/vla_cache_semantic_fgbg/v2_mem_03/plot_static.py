#!/usr/bin/env python3
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--summary',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=list(csv.DictReader(a.summary.open()));a.out.mkdir(parents=True,exist_ok=True)
fig,ax=plt.subplots(figsize=(7,5))
for split,marker in [('calibration','o'),('assessment','s')]:
 r=sorted([x for x in rows if x['partition']==split and x['suite']=='all' and x['kind']=='eligible'],key=lambda x:int(x['threshold']));x=[100*float(z['static_coverage_task_equal']) for z in r];y=[100*float(z['eligible_retention_task_equal']) for z in r];ax.plot(x,y,marker=marker,label=split)
 for z,xx,yy in zip(r,x,y):ax.annotate('S='+z['threshold'],(xx,yy),xytext=(4,4),textcoords='offset points',fontsize=8)
ax.set(xlabel='Static eligible patches (% of all patches; task equal)',ylabel='Next-decision eligible retention (%; task equal)',title='Eligibility retention versus static coverage');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(a.out/'static_coverage_persistence.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,5))
for split,marker in [('calibration','o'),('assessment','s')]:
 r=sorted([x for x in rows if x['partition']==split and x['suite']=='all' and x['kind']=='eligible'],key=lambda x:int(x['threshold']));x=[100*float(z['static_coverage_task_equal']) for z in r];y=[100*float(z['feature_change_task_equal']) for z in r];ax.plot(x,y,marker=marker,label=split)
 for z,xx,yy in zip(r,x,y):ax.annotate('S='+z['threshold'],(xx,yy),xytext=(4,4),textcoords='offset points',fontsize=8)
ax.set(xlabel='Static eligible patches (% of all patches; task equal)',ylabel='Next-decision feature changes (%; task equal)',title='Coverage versus frozen-threshold feature change');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(a.out/'static_pareto_tradeoff.png',dpi=180)
