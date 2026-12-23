#!/usr/bin/env python3
"""Summarize MEM-03D recycling exposure and verify N=1 replication."""
import argparse,csv,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np

ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--outdir',type=Path,required=True);a=ap.parse_args();a.outdir.mkdir(parents=True,exist_ok=True)
num=('statistics_age','raw_missed','missed_not_fg','missed_not_gripper','missed_eligible','counterfactual_omitted_rows_on_missed','counterfactual_total_omitted','baseline_total_omitted','membership_changed')
agg=defaultdict(lambda:{k:[] for k in num}); ep=defaultdict(lambda:{k:0 for k in num}); rows=0; n1bad=[]
with a.input.open() as f:
 for r in csv.DictReader(f):
  rows+=1; key=(r['partition'],r['suite'],int(r['interval']),r['mechanism']); ekey=(*key,r['episode']); vals={k:int(r[k]) for k in num}
  for k,v in vals.items():agg[key][k].append(v);ep[ekey][k]+=v
  if int(r['interval'])==1:
   if vals['raw_missed'] or vals['missed_eligible'] or vals['counterfactual_omitted_rows_on_missed'] or vals['membership_changed'] or vals['counterfactual_total_omitted']!=vals['baseline_total_omitted']:
    n1bad.append({'episode':r['episode'],'step':int(r['step']),'mechanism':r['mechanism']})
   if r['counterfactual_layer_omissions']!=r['baseline_layer_omissions']:
    n1bad.append({'episode':r['episode'],'step':int(r['step']),'mechanism':r['mechanism'],'layer_vector_mismatch':True})
out=[]
for key,v in sorted(agg.items()):
 p,s,n,m=key; o={'partition':p,'suite':s,'interval':n,'mechanism':m,'decision_rows':len(v['raw_missed'])}
 for k,x in v.items():
  ar=np.asarray(x,float);o[k+'_mean']=float(np.mean(ar));o[k+'_median']=float(np.median(ar));o[k+'_p95']=float(np.percentile(ar,95));o[k+'_max']=float(np.max(ar));o[k+'_sum']=int(np.sum(ar))
 ee=[val['raw_missed'] for ek,val in ep.items() if ek[:4]==key]
 o['episodes']=len(ee);o['raw_missed_episode_equal_mean']=float(np.mean(ee)) if ee else 0
 out.append(o)
with (a.outdir/'mem03d_recycling_summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=out[0].keys());w.writeheader();w.writerows(out)
n1={k:v for k,v in agg.items() if k[2]==1};n1_rows=sum(len(v['raw_missed']) for v in n1.values());valid={'rows':rows,'expected_rows':41864*5*3,'n1_rows':n1_rows,'expected_n1_rows':41864*3,'n1_any_reconstruction_mismatches':len(n1bad),'n1_sample_mismatches':n1bad[:20],'intervals':sorted({k[2] for k in agg}),'mechanisms':sorted({k[3] for k in agg}),'valid':rows==41864*5*3 and n1_rows==41864*3 and not n1bad,'scope':'Saved statistics under frozen recorded observations; not actual attention savings, KV errors, latency, or closed-loop behavior.'}
(a.outdir/'mem03d_summary_validation.json').write_text(json.dumps(valid,indent=2)+'\n');print(json.dumps(valid,indent=2))
