#!/usr/bin/env python3
"""Compact exploratory plots from the saved, paired diagnostic records."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis'
FIG=OUT/'figures';FIG.mkdir(parents=True,exist_ok=True)
def rows(name):
    p=OUT/name
    return list(csv.DictReader(p.open())) if p.exists() else []

# Equal selected-cell pooled role exposure; show roles separately.
r=rows('scenario_role_exposure_summary.csv')
roles=('manipulated_objects','destination_objects','robot_arm','robot_gripper','robot_mount')
taus=('0.409','0.475','0.500')
fig,ax=plt.subplots(figsize=(11,5.5));x=np.arange(len(roles));width=.24
for j,tau in enumerate(taus):
    vals=[]
    for role in roles:
        v=[float(z['pooled_reuse_exposure']) for z in r if z['threshold']==tau and z['role']==role and z['pooled_reuse_exposure']]
        vals.append(100*np.mean(v) if v else 0)
    ax.bar(x+(j-1)*width,vals,width,label=tau)
ax.set_xticks(x,roles,rotation=18,ha='right');ax.set_ylabel('Role occupancy overlapping actual reuse (%)')
ax.set_title('Selected six-cell role exposure (equal-weighted across cells)');ax.legend(title='BG-streak threshold');ax.grid(axis='y',alpha=.2);fig.tight_layout()
fig.savefig(FIG/'role_reuse_exposure_by_threshold.png',dpi=160);plt.close(fig)

# Layerwise projection mismatch, selected cases, mean across cases (do not pool tokens as episodes).
r=rows('layerwise_kv_error_metrics.csv')
for group,name in [('recomputed','recomputed_context_error'),('reused','reused_temporal_drift')]:
    fig,ax=plt.subplots(figsize=(9,5))
    for kind,ls in [('k','-'),('v','--')]:
        for tau in taus:
            d=[z for z in r if z['group']==group and z['tensor']==kind and z.get('scenario','').endswith('tau'+tau)]
            if not d:continue
            d=sorted(d,key=lambda z:int(z['layer']))
            ykey='context_error_l2' if group=='recomputed' else 'temporal_drift_l2'
            ax.plot([int(z['layer']) for z in d],[float(z[ykey]) for z in d],linestyle=ls,label=f'{kind.upper()} tau={tau}')
    ax.set_xlabel('Llama layer');ax.set_ylabel('Role-weighted token-tensor L2 error')
    ax.set_title('First-reuse step: '+group.replace('_',' '));ax.grid(alpha=.2);ax.legend(ncol=2,fontsize=8);fig.tight_layout()
    fig.savefig(FIG/f'{name}.png',dpi=160);plt.close(fig)

r=rows('attention_distortion_metrics.csv')
if r:
    fig,ax=plt.subplots(figsize=(8,5))
    vals=[float(z['normalized_js_divergence']) for z in r if z.get('normalized_js_divergence') not in ('',None,'None')]
    labs=[z['scenario'].replace('/','\n') for z in r if z.get('normalized_js_divergence') not in ('',None,'None')]
    ax.bar(np.arange(len(vals)),vals);ax.set_xticks(np.arange(len(vals)),labs,rotation=90,fontsize=6)
    ax.set_ylabel('Jensen–Shannon divergence');ax.set_title('Fresh vs assembled layer-15 visual relevance');ax.grid(axis='y',alpha=.2);fig.tight_layout()
    fig.savefig(FIG/'attention_js_by_case.png',dpi=160);plt.close(fig)

r=rows('attention_intervention_metrics.csv')
if r:
    fig,ax=plt.subplots(figsize=(10,5.5))
    names=[];means=[];errs=[]
    for name in sorted(set(z['condition'].split('_seed_')[0] for z in r)):
        v=[float(z['translation_mae_vs_fresh'])+float(z['rotation_mae_vs_fresh'])+float(z['gripper_abs_delta_vs_fresh']) for z in r if z['condition'].split('_seed_')[0]==name and z.get('translation_mae_vs_fresh')]
        if v:names.append(name);means.append(np.mean(v));errs.append(np.std(v))
    ax.bar(np.arange(len(names)),means,yerr=errs);ax.set_xticks(np.arange(len(names)),names,rotation=18,ha='right')
    ax.set_ylabel('Sum of per-group decoded action MAEs vs Fresh');ax.set_title('Step-2 single-decision attention interventions (diagnostic scale)')
    ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(FIG/'attention_intervention_action_error.png',dpi=160);plt.close(fig)
print(json.dumps({'figures':[p.name for p in FIG.glob('*.png')]}))
