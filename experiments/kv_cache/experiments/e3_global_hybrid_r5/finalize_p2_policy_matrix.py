#!/usr/bin/env python3
"""Validate complete P2 episodes and generate compact comparison report."""
from __future__ import annotations
import csv, hashlib, json, statistics, time
from pathlib import Path

HERE=Path(__file__).resolve();ROOT=HERE.parents[4]
OUT=ROOT/'experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse'
MATRIX=OUT/'policy_matrix'
ARMS=('Fresh_OpenVLA','S0_semantic_gripper_tr0','S1_semantic_gripper_tr20',
      'T0_semantic_temporal_gripper_tr0','T1_semantic_temporal_gripper_tr20')

def load(path):return json.loads(Path(path).read_text())
def atomic_json(path,value):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
 tmp.write_text(json.dumps(value,indent=2,sort_keys=True,default=str)+'\n');tmp.replace(p)
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 fresh=load(MATRIX/'Fresh_OpenVLA/summary.json')
 selective=load(MATRIX/'configuration_summary.json')
 if fresh.get('status')!='complete' or len(fresh.get('scenarios',[]))!=9:
  raise RuntimeError('Fresh control is not a complete nine-scenario run')
 if selective.get('status')!='complete':raise RuntimeError('Selective P2 matrix is not complete')
 by_name={r['configuration']:r for r in selective.get('configs',[])}
 if set(by_name)!=set(ARMS[1:]):raise RuntimeError(f'Unexpected selective arms: {sorted(by_name)}')
 rows=[]
 fresh_s=fresh['scenarios']
 rows.append({'configuration':'Fresh OpenVLA','episodes':len(fresh_s),'successes':sum(bool(x['success']) for x in fresh_s),
  'mean_steps':statistics.mean(x['steps'] for x in fresh_s),'actual_reuse_all_decisions':0.0,
  'mean_end_to_end_latency_ms':fresh['mean_latency_ms_equal_scenario'],'feature_space':'none','similarity_threshold':None})
 for arm in ARMS[1:]:
  r=by_name[arm]
  if r['episodes']!=9:raise RuntimeError(f'{arm}: expected 9 episodes, found {r["episodes"]}')
  rows.append({'configuration':arm,'episodes':r['episodes'],'successes':r['successes'],'mean_steps':r['mean_steps'],
   'actual_reuse_all_decisions':r['actual_reuse_all_decisions'],'mean_end_to_end_latency_ms':r['mean_end_to_end_latency_ms'],
   'feature_space':r.get('temporal_gate_feature_space'),'similarity_threshold':r.get('temporal_gate_similarity_threshold'),
   'mean_semantic_fg_coverage':r['mean_semantic_fg_coverage'],'mean_mandatory_fg_coverage':r['mean_mandatory_fg_coverage'],
   'mean_temporally_unsafe_tokens':r['mean_temporally_unsafe_tokens'],'mean_attention_protected_tokens':r['mean_attention_protected_tokens'],
   'actual_k_projection_rows_skipped':r['actual_k_projection_rows_skipped'],'actual_v_projection_rows_skipped':r['actual_v_projection_rows_skipped'],
   'mean_selection_overhead_ms':r['mean_selection_overhead_ms'],'mean_full_refresh_latency_ms':r['mean_full_refresh_latency_ms'],
   'mean_selective_latency_ms':r['mean_selective_latency_ms'],'detector_fallback_fraction':r['detector_fallback_fraction']})
 csv_path=MATRIX/'p2_final_comparison.csv';csv_path.parent.mkdir(parents=True,exist_ok=True)
 with csv_path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
 report=['# P2 — Semantic-temporal K/V reuse policy evaluation','',
  '**Status: completed regression evaluation.** The nine LIBERO Spatial cells are a previously used regression benchmark, not a blind holdout. Each arm follows its own trajectory; scenario differences are paired by task/state/seed, not identical trajectories.','',
  '## Configuration','',
  '- Original E3 Expanded epoch-26 semantic checkpoint; RAW sigmoid cosine threshold 0.475.',
  '- Frozen gripper detector and existing 3×3 mask; BG-streak-5; rolling per-token K/V source.',
  f"- Source-aligned temporal feature: `{selective['configs'][0]['temporal_gate_feature_space']}` at cosine threshold `{selective['configs'][0]['temporal_gate_similarity_threshold']}`.",
  '- Four selective arms: attention protection disabled or 20%, each with temporal gating disabled or enabled; plus contemporaneous Fresh OpenVLA.',
  '- Same task IDs 4/5/7, initial states 0/1/2, seed 7, 10 settling actions and horizon 220.',
  '- The temporal gate refreshes only eligible semantic/gripper BG whose current feature differs from its actual stored K/V source below the frozen threshold. Fresh K/V source steps and feature source steps were checked at every decision.',
  '', '## Results','',
  '| Configuration | Success | Mean steps | Actual visual reuse | Mean latency (ms) | Temporal feature / tau |',
  '|---|---:|---:|---:|---:|---|']
 for r in rows:
  tau='—' if r.get('similarity_threshold') is None else f"{r['feature_space']} / {r['similarity_threshold']:.3f}"
  report.append(f"| {r['configuration']} | {r['successes']}/{r['episodes']} | {r['mean_steps']:.1f} | {100*r['actual_reuse_all_decisions']:.2f}% | {r['mean_end_to_end_latency_ms']:.2f} | {tau} |")
 report += ['', '## Interpretation constraints','',
  '- The contemporaneous Fresh arm includes the projection-row monitor; its timings are compared only within this run and are not directly equated to historical timing.',
  '- The temporal gate was calibrated on the same nine historical regression trajectories because no separate offline trajectories were available. The policy outcomes therefore remain regression results, not independent validation.',
  '- P0 showed that selective projection and dense substitution are not fully action-equivalent: exact decoded action tokens agreed on 100/108 observations. This numerical residual is a confound for behavior attribution and remains disclosed.',
  '- Reuse percentage and omitted K/V projection rows are not equivalent to end-to-end acceleration. Reported latency includes the complete policy call.',
  '- This evaluates the combined policy; outcomes cannot isolate causal effects of individual tokens or mechanisms.',
  '', '## Artifacts','',
  '- `p2_final_comparison.csv`: compact five-configuration summary.',
  '- `scenario_results.csv`, `per_decision_metrics.csv`, `role_protection_metrics.csv`, `projection_skip_metrics.csv`: complete episode and decision metrics.',
  '- Per-arm episode JSON and aligned diagnostic NPZ files are local ignored artifacts under each arm directory.',
  '- `RUN_STATUS.json` records completion. Raw datasets and checkpoints are not published.',
  '', f"- Final comparison SHA-256: `{sha(csv_path)}`.", '']
 (MATRIX/'SEMANTIC_TEMPORAL_POLICY_REPORT.md').write_text('\n'.join(report))
 atomic_json(MATRIX/'RUN_STATUS.json',{'status':'complete','stage':'P2_policy_evaluation_and_report','episodes':45,
  'arms':list(ARMS),'report':'SEMANTIC_TEMPORAL_POLICY_REPORT.md','comparison_csv':'p2_final_comparison.csv','updated_unix':time.time()})
 parent=load(OUT/'RUN_STATUS.json');parent.update({'closed_loop_status':'complete','closed_loop_episodes':45,
  'closed_loop_report':str(MATRIX/'SEMANTIC_TEMPORAL_POLICY_REPORT.md'),'updated_unix':time.time()});atomic_json(OUT/'RUN_STATUS.json',parent)
 print(json.dumps({'status':'complete','report':str(MATRIX/'SEMANTIC_TEMPORAL_POLICY_REPORT.md'),'rows':rows},indent=2))
if __name__=='__main__':main()
