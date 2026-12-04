#!/usr/bin/env python3
"""Append the completed, predeclared FG-threshold comparison to the E3 report."""
import csv, json, os
from pathlib import Path

REPO = Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
PARENT = REPO/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5'
ROOT = PARENT/'bg_streak5/threshold_sweep'
BASE_TAU = 0.409
TAUS = (0.430, 0.450, 0.475, 0.500, 0.525)

def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=fields, lineterminator='\n'); w.writeheader(); w.writerows(rows)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def main():
    rows=[]; per_scenario=[]
    for tau in TAUS:
        tag=f'threshold_{tau:.3f}'.replace('.','p')
        d=ROOT/tag
        summary=json.loads((d/'summary.json').read_text())
        config=json.loads((d/'configuration.json').read_text())
        if summary.get('status')!='complete' or abs(float(summary.get('threshold',-1))-tau)>1e-9:
            raise RuntimeError(f'Incomplete or mismatched result for threshold {tau}: {summary.get("status")}')
        if abs(float(config.get('threshold',-1))-tau)>1e-9:
            raise RuntimeError(f'Configuration threshold mismatch for {tau}')
        fg=summary['mean_semantic_fg_per_decision']/256
        row={'configuration':f'E3 Global BG-streak-5 threshold {tau:.3f}','threshold':tau,
             'mean_fg_patches':summary['mean_semantic_fg_per_decision'],
             'mean_fg_fraction':fg,'mean_predicted_bg_fraction':1-fg,
             'successes':summary['successes'],'scenario_count':summary['scenario_count'],
             'success_rate':summary['success_rate'],'mean_steps':summary['mean_steps'],
             'reuse_coverage_all_decisions':summary['actual_reuse_coverage_all_decisions'],
             'actual_k_rows_skipped':summary['actual_k_projection_rows_skipped'],
             'actual_v_rows_skipped':summary['actual_v_projection_rows_skipped'],
             'mean_bg_streak_refreshes_per_decision':summary['mean_bg_streak_refreshes_per_decision'],
             'mean_attention_protected_per_decision':summary['mean_attention_protected_per_decision'],
             'mean_policy_latency_ms':summary['mean_policy_latency_ms'],
             'run_fingerprint':summary['run_fingerprint'],'result_dir':str(d.relative_to(PARENT))}
        rows.append(row)
        for s in summary['scenario_results']:
            per_scenario.append({'threshold':tau,**s})
    rows.sort(key=lambda r:r['threshold'])
    per_scenario.sort(key=lambda r:(r['threshold'],r['task_id'],r['state_id']))
    write_csv(ROOT/'per_scenario_metrics.csv',per_scenario)
    parent_summary=json.loads((PARENT/'summary.json').read_text())
    old_bg=json.loads((PARENT/'bg_streak5/summary.json').read_text())
    arms=parent_summary['arms']
    def hist(name, key, tau=None, fg_patches=None):
        x=arms[key]
        fg_fraction=(fg_patches/256) if fg_patches is not None else None
        return {'configuration':name,'threshold':tau,'mean_fg_patches':fg_patches,
            'mean_fg_fraction':fg_fraction,'mean_predicted_bg_fraction':(1-fg_fraction) if fg_fraction is not None else None,
            'successes':x['successes'],'scenario_count':x['episodes'],'success_rate':x['successes']/x['episodes'],
            'mean_steps':x['mean_steps'],'reuse_coverage_all_decisions':x['reuse_coverage_all_decisions'],
            'actual_k_rows_skipped':x['actual_k_projection_rows_skipped'],
            'actual_v_rows_skipped':x['actual_v_projection_rows_skipped'],
            'mean_policy_latency_ms':x['latency_ms']['mean'],'result_dir':'parent experiment; previous run'}
    historical=[hist('Fresh, previous run','fresh'),
                hist('E2 R5, previous run','e2_r5',0.417,224.08115419296664),
                hist('E3 Global R5, previous run','e3_global_r5',0.409,211.82598235765838)]
    fg=old_bg['mean_semantic_fg_per_decision']/256
    streak_row={'configuration':'E3 Global BG-streak-5, original threshold run','threshold':BASE_TAU,
        'mean_fg_patches':old_bg['mean_semantic_fg_per_decision'],'mean_fg_fraction':fg,
        'mean_predicted_bg_fraction':1-fg,'successes':old_bg['successes'],
        'scenario_count':old_bg['scenario_count'],'success_rate':old_bg['success_rate'],
        'mean_steps':old_bg['mean_steps'],'reuse_coverage_all_decisions':old_bg['actual_reuse_coverage_all_decisions'],
        'actual_k_rows_skipped':old_bg['actual_k_projection_rows_skipped'],
        'actual_v_rows_skipped':old_bg['actual_v_projection_rows_skipped'],
        'mean_policy_latency_ms':old_bg['mean_policy_latency_ms'],'result_dir':'bg_streak5; previous completed run'}
    all_rows=historical+[streak_row]+rows
    write_csv(ROOT/'threshold_summary.csv',all_rows)
    summary={'status':'complete','threshold_definition':'foreground iff max query score, with score=sigmoid(cosine), is >= threshold',
       'evaluated_thresholds':[BASE_TAU,*TAUS], 'new_closed_loop_scenarios':len(TAUS)*9,
       'threshold_rows':all_rows,
       'interpretation':'Threshold changes are evaluated in separate closed-loop runs. Foreground/background fractions are means over evaluated decisions; actual reuse also depends on attention protection and the five-consecutive-background refresh rule.',
       'protocol':'Each threshold uses tasks 4, 5, 7 x initial states 0, 1, 2; seed 7; horizon 220; same checkpoints, prompt generation, rolling cache, top-10% attention rule and BG streak limit. Each arm begins from its specified initial state; trajectories diverge by policy action.'}
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    table='| Configuration | FG threshold | Mean FG patches / 256 | FG classified | BG classified | Success | Mean steps | Actual reuse | K/V rows skipped | Mean latency (ms) |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n'
    for r in all_rows:
        fmt=lambda v: '—' if v is None else f'{v:.1f}'
        pct=lambda v: '—' if v is None else f'{v*100:.1f}%'
        tau='—' if r['threshold'] is None else f"{r['threshold']:.3f}"
        table+=f"| {r['configuration']} | {tau} | {fmt(r['mean_fg_patches'])} | {pct(r['mean_fg_fraction'])} | {pct(r['mean_predicted_bg_fraction'])} | {r['successes']}/{r['scenario_count']} | {r['mean_steps']:.1f} | {r['reuse_coverage_all_decisions']*100:.2f}% | {r['actual_k_rows_skipped']:,} / {r['actual_v_rows_skipped']:,} | {r['mean_policy_latency_ms']:.2f} |\n"
    section=("\n\n---\n\n## Addendum — E3 BG-streak-5 foreground-threshold comparison\n\n"
      "This additive comparison tests the five requested external FG probability thresholds under the rolling BG-streak-5 policy. The table also includes Fresh, E2 R5, and E3 Global R5 from their prior run, plus the 0.409 BG-streak-5 baseline. The prior-run controls were not rerun. The E3 score remains `sigmoid(cosine)`; only the classification comparison changes. A patch is semantic FG when the maximum score across the task's queries is at least the listed threshold. Each threshold has its own independent nine-scenario run directory. FG/BG fractions are unavailable for Fresh because it has no semantic classifier; em dashes are used rather than inferred values.\n\n"
      "### Results\n\n"+table+"\n"
      "The predicted FG/BG columns are classification proportions averaged over each run's policy decisions. They are not segmentation accuracy. The actual reuse column includes the attention-protection and fifth-consecutive-BG refresh rules, so it is not equal to predicted BG percentage. K/V row omissions are projection work avoided and do not by themselves establish end-to-end acceleration.\n\n"
      "### Protocol and limitations\n\n"
      "Each threshold uses the established tasks 4, 5, and 7 with initial states 0, 1, and 2, seed 7, horizon 220, frozen checkpoints, task prompts, rolling cache semantics, top-10% attention protection, and BG streak limit 5. Closed-loop trajectories can diverge, so comparisons are scenario-paired, not identical-frame causal comparisons. This is the established regression benchmark, not a blind holdout. No training or model/checkpoint modification was performed.\n\n"
      "Per-threshold full metrics are under `bg_streak5/threshold_sweep/threshold_0pXXX/`; aggregate machine-readable results are in `threshold_sweep/summary.json`, `threshold_summary.csv`, and `per_scenario_metrics.csv`.\n")
    report=PARENT/'EXPERIMENT_REPORT.md'; text=report.read_text()
    marker='## Addendum — E3 BG-streak-5 foreground-threshold comparison'
    if marker in text: text=text[:text.index(marker)].rstrip()
    report.write_text(text.rstrip()+section+'\n')
    add=ROOT/'ADDENDUM.md'; add.write_text('# E3 BG-streak-5 threshold comparison\n\n'+table+'\nSee `summary.json`, `threshold_summary.csv`, and `per_scenario_metrics.csv` for aggregate and per-cell results. Each threshold directory contains the complete episode and decision metrics.\n')
    print(json.dumps({'status':'complete','thresholds':[BASE_TAU,*TAUS], 'report':str(report), 'summary':str(ROOT/'summary.json')},indent=2))

if __name__=='__main__': main()
