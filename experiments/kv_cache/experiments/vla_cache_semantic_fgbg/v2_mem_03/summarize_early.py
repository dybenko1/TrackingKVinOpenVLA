#!/usr/bin/env python3
"""Summarize corrected MEM-03C per-decision/policy rows and check invariants."""
import argparse, csv, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np

POLICIES = ("V2", "KEEP_A", "B0", "B25", "B50", "B75", "B100")
ADMISSIONS = ("B0", "B25", "B50", "B75", "B100")

def arr(s):
    x = np.asarray([int(v) for v in s.split(";")], dtype=np.int64)
    if x.shape != (32,): raise ValueError(f"expected 32 layer values, got {x.shape}")
    return x

def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with path.open("w", newline="") as f:
            fields=list(dict.fromkeys(k for row in rows for k in row))
            w=csv.DictWriter(f,fieldnames=fields,extrasaction="raise");w.writeheader();w.writerows(rows)

def omitted_row_savings(baseline_processed, counterfactual_processed):
    """Return hidden-state and per-projection row savings without double-counting."""
    base=np.asarray(baseline_processed,dtype=np.int64);cf=np.asarray(counterfactual_processed,dtype=np.int64)
    if base.shape!=cf.shape: raise ValueError('per-layer shapes differ')
    rows=int(np.sum(base-cf))
    return {'hidden_state_rows':rows,'k_projection_rows':rows,'v_projection_rows':rows}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--validation',type=Path,required=True);ap.add_argument('--outdir',type=Path,required=True);ap.add_argument('--hidden-size',type=int,default=4096);a=ap.parse_args()
    val=json.loads(a.validation.read_text()); failures=[]
    if not val.get('valid'): failures.append('upstream corrected C row-level validation is not valid')
    groups=defaultdict(list); decisions=defaultdict(dict); layer=defaultdict(lambda:[0]*32); lengths=defaultdict(lambda:[[] for _ in range(32)])
    with a.input.open() as f:
        for r in csv.DictReader(f):
            p=r['policy'];key=(r['partition'],r['suite'],int(r['task']),r['episode'],int(r['step']))
            if p not in POLICIES: failures.append(f'unknown policy {p}');continue
            x=arr(r['layer_omissions']);
            if int(x.sum())!=int(r['omitted']): failures.append(f'row total mismatch {key}/{p}')
            groups[(r['partition'],r['suite'],int(r['task']),r['episode'],p)].append(r)
            decisions[key][p]=x
            layer[(r['partition'],p)]=[u+int(256-v) for u,v in zip(layer[(r['partition'],p)],x)]
            for i,v in enumerate(x): lengths[(r['partition'],p)][i].append(256-int(v))
            if r['age_mean'] not in ('','None') and float(r['age_mean'])<0: failures.append(f'negative age {key}/{p}')
    for key,pol in decisions.items():
        if set(pol)!=set(POLICIES): failures.append(f'policy row set incomplete at {key}')
        elif not np.array_equal(pol['V2'],pol['KEEP_A']): failures.append(f'KEEP-A processed rows differ from V2 {key}')
        elif not np.array_equal(pol['KEEP_A'],pol['B0']): failures.append(f'B0 differs from KEEP-A {key}')
        if set(ADMISSIONS).issubset(pol):
            for l in range(32):
                n=[int((pol[p][l])) for p in ADMISSIONS]
                # omitted rows must be nondecreasing as admission rises.
                if any(x>y for x,y in zip(n,n[1:])): failures.append(f'nonmonotonic omissions {key}/layer{l}')
    # Per-task summaries and partition/suite/policy summaries, keeping decision-pooled means explicit.
    episode_rows=[]; summary=[]
    for key,rr in sorted(groups.items()):
        part,suite,task,episode,policy=key;n=len(rr)
        d={'partition':part,'suite':suite,'task':task,'episode':episode,'policy':policy,'decisions':n}
        for field in ('omitted','baseline_omitted','additional_omitted','eligible_count','static_count'):
            values=np.asarray([int(x[field]) for x in rr],dtype=float);d[field+'_mean']=float(values.mean());d[field+'_sum']=int(values.sum())
        for field in ('age_mean','source_drift_mean'):
            v=np.asarray([float(x[field]) for x in rr if x[field] not in ('','None')],dtype=float)
            d[field+'_mean']=float(v.mean()) if len(v) else None;d[field+'_p95_decision_mean']=float(np.percentile(v,95)) if len(v) else None
        d['layer_omissions_mean']=';'.join(f'{v:.5f}' for v in (np.asarray([arr(x['layer_omissions']) for x in rr]).mean(axis=0)))
        episode_rows.append(d)
    write(a.outdir/'mem03c_episode_policy_summary.csv',episode_rows)
    agg=defaultdict(list)
    for r in episode_rows: agg[(r['partition'],r['suite'],int(r['task']),r['policy'])].append(r)
    task_rows=[]
    for (part,suite,task,pol),rr in sorted(agg.items()):
        out={'partition':part,'suite':suite,'task':task,'policy':pol,'episodes':len(rr),'decisions':sum(x['decisions'] for x in rr)}
        for field in ('omitted','baseline_omitted','additional_omitted','eligible_count','static_count','age_mean','source_drift_mean'):
            vs=[x[field+'_mean'] for x in rr if x[field+'_mean'] is not None];out[field+'_episode_equal_mean']=float(np.mean(vs)) if vs else None
        out['source_drift_episode_equal_p95']=float(np.mean([x['source_drift_mean_p95_decision_mean'] for x in rr if x['source_drift_mean_p95_decision_mean'] is not None])) if any(x['source_drift_mean_p95_decision_mean'] is not None for x in rr) else None
        task_rows.append(out)
    write(a.outdir/'mem03c_task_policy_summary.csv',task_rows)
    suites=defaultdict(list)
    for r in task_rows: suites[(r['partition'],r['suite'],r['policy'])].append(r)
    for (part,suite,pol),rr in sorted(suites.items()):
        out={'partition':part,'suite':suite,'policy':pol,'tasks':len(rr),'episodes':sum(x['episodes'] for x in rr),'decisions':sum(x['decisions'] for x in rr)}
        for field in ('omitted','baseline_omitted','additional_omitted','eligible_count','static_count','age_mean','source_drift_mean'):
            vs=[x[field+'_episode_equal_mean'] for x in rr if x[field+'_episode_equal_mean'] is not None];out[field+'_task_equal_mean']=float(np.mean(vs)) if vs else None
        out['source_drift_episode_equal_p95']=float(np.mean([x['source_drift_episode_equal_p95'] for x in rr if x['source_drift_episode_equal_p95'] is not None])) if any(x['source_drift_episode_equal_p95'] is not None for x in rr) else None
        summary.append(out)
    write(a.outdir/'mem03c_suite_summary.csv',summary)
    # Suite-stratified task-cluster bootstrap for means and paired drift deltas.
    rng=np.random.default_rng(123); boot=[]
    for part in ('calibration','assessment'):
        rows=[x for x in task_rows if x['partition']==part]
        by_suite=defaultdict(list)
        for x in rows: by_suite[x['suite']].append(x)
        for pol in POLICIES:
            for metric in ('omitted_episode_equal_mean','additional_omitted_episode_equal_mean','age_mean_episode_equal_mean','source_drift_mean_episode_equal_mean'):
                suite_values={s:[x[metric] for x in rr if x['policy']==pol and x[metric] is not None] for s,rr in by_suite.items()}
                if not all(suite_values.values()): continue
                draws=[]
                for _ in range(2000):
                    sm=[]
                    for s,vals in suite_values.items():
                        v=np.asarray(vals,float);sm.extend(v[rng.integers(0,len(v),size=len(v))].tolist())
                    draws.append(float(np.mean(sm)))
                point=float(np.mean([v for vs in suite_values.values() for v in vs]))
                boot.append({'partition':part,'policy':pol,'metric':metric,'estimate':point,'bootstrap95_low':float(np.percentile(draws,2.5)),'bootstrap95_high':float(np.percentile(draws,97.5)),'task_clusters':sum(map(len,suite_values.values())),'replicates':2000,'seed':123})
        # Paired policy-vs-KEEP_A source-drift and omission deltas, resampling task IDs within suite.
        for pol in ADMISSIONS[1:]:
            for metric in ('additional_omitted_episode_equal_mean','source_drift_mean_episode_equal_mean'):
                paired=defaultdict(dict)
                for x in rows:
                    if x['policy'] in ('KEEP_A',pol): paired[(x['suite'],x['task'])][x['policy']]=x[metric]
                values={s:[v[pol]-v['KEEP_A'] for (ss,_),v in paired.items() if ss==s and pol in v and 'KEEP_A' in v and v[pol] is not None and v['KEEP_A'] is not None] for s in by_suite}
                if not all(values.values()): continue
                draws=[]
                for _ in range(2000):
                    sm=[]
                    for s,vs in values.items():
                        ar=np.asarray(vs,float);sm.extend(ar[rng.integers(0,len(ar),size=len(ar))].tolist())
                    draws.append(float(np.mean(sm)))
                point=float(np.mean([v for vs in values.values() for v in vs]))
                boot.append({'partition':part,'policy':pol,'vs':'KEEP_A','metric':'delta_'+metric,'estimate':point,'bootstrap95_low':float(np.percentile(draws,2.5)),'bootstrap95_high':float(np.percentile(draws,97.5)),'task_clusters':sum(map(len,values.values())),'replicates':2000,'seed':123})
    write(a.outdir/'mem03c_task_cluster_bootstrap.csv',boot)
    # Per-partition/per-policy layer counts plus sequence-length distributions/alignment crossings.
    layer_rows=[]
    length_freq=[]
    for part in ('calibration','assessment'):
        for pol in POLICIES:
            base=lengths[(part,pol)]
            baseline=lengths[(part,'V2')]
            for l,v0 in enumerate(base):
                v=np.asarray(v0,dtype=np.int32)
                b=np.asarray(baseline[l],dtype=np.int32)
                if len(b)!=len(v): raise ValueError(f'baseline/counterfactual decision alignment mismatch: {part}/{pol}/layer{l}')
                crossings={}
                for m in (8,16,32,64):
                    changed=np.floor_divide(v,m)!=np.floor_divide(b,m)
                    crossings[f'alignment_bin_changes_{m}']=int(changed.sum())
                    crossings[f'alignment_bin_changes_down_{m}']=int(np.count_nonzero(changed & (v<b)))
                    crossings[f'alignment_bin_changes_up_{m}']=int(np.count_nonzero(changed & (v>b)))
                layer_rows.append({'partition':part,'policy':pol,'layer_index':l,'mean_processed':float(v.mean()),'median_processed':float(np.median(v)),'p95_processed':float(np.percentile(v,95)),'min_processed':int(v.min()),'max_processed':int(v.max()),'unique_lengths':len(np.unique(v)),'decisions':len(v),**crossings})
                u,c=np.unique(v,return_counts=True)
                length_freq.extend({'partition':part,'policy':pol,'layer_index':l,'processed_length':int(x),'frequency':int(y),'fraction':float(y/len(v))} for x,y in zip(u,c))
    write(a.outdir/'mem03c_layer_workload.csv',layer_rows)
    write(a.outdir/'mem03c_sequence_length_frequency.csv',length_freq)
    # Exact per-layer accumulated processed rows and projection-row opportunities relative to V2.
    rowdiff=[]
    for part in ('calibration','assessment'):
        base=layer[(part,'V2')]
        for pol in POLICIES:
            vals=layer[(part,pol)]
            for l,(b,c) in enumerate(zip(base,vals)):
                rowdiff.append({'partition':part,'policy':pol,'layer_index':l,'v2_processed_rows':b,'policy_processed_rows':c,'hidden_rows_omitted_vs_v2':b-c,'k_projection_rows_omitted_vs_v2':b-c,'v_projection_rows_omitted_vs_v2':b-c})
    write(a.outdir/'mem03c_per_layer_row_counts.csv',rowdiff)
    accounting=[]
    for part in ('calibration','assessment'):
        for pol in POLICIES:
            if pol=='V2': continue
            b=np.asarray(layer[(part,'V2')],dtype=np.int64);c=np.asarray(layer[(part,pol)],dtype=np.int64)
            delta=omitted_row_savings(b,c)
            per_proj_flops=2*a.hidden_size*a.hidden_size
            accounting.append({'partition':part,'policy':pol,'hidden_state_rows_omitted_vs_v2':delta['hidden_state_rows'],'k_projection_rows_omitted_vs_v2':delta['k_projection_rows'],'v_projection_rows_omitted_vs_v2':delta['v_projection_rows'],'hidden_state_rows_omitted_vs_keep_a':delta['hidden_state_rows'],'estimated_k_projection_flops_saved':delta['k_projection_rows']*per_proj_flops,'estimated_v_projection_flops_saved':delta['v_projection_rows']*per_proj_flops,'estimated_k_plus_v_projection_flops_saved':(delta['k_projection_rows']+delta['v_projection_rows'])*per_proj_flops,'hidden_size':a.hidden_size,'note':'K and V counts are separate projection rows, not extra hidden-state savings; these FLOPs cover K/V linear projections only. Attention retains the full absolute KV context and Q computation, so attention FLOPs are unchanged.'})
    write(a.outdir/'mem03c_accounting_summary.csv',accounting)
    report={'input_rows':sum(len(v) for v in groups.values()),'expected_rows':int(val.get('decisions',0))*7,'distinct_decisions':len(decisions),'policy_counts':{p:sum(1 for g in groups.values() for r in g if r['policy']==p) for p in POLICIES},'partition_layer_count_rows':len(layer_rows),'per_layer_count_rows':len(rowdiff),'errors':failures,'valid':not failures,'limitations':['Projection-row differences count K and V rows separately but are not hidden-state FLOPs.','No counterfactual K/V tensors, measured latency or episode success are produced.','Hardware dimensions are sequence-length diagnostics; they do not establish Jetson speedup.']}
    a.outdir.mkdir(parents=True,exist_ok=True);(a.outdir/'mem03c_summary_validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    if failures: raise SystemExit(1)

if __name__=='__main__': main()
