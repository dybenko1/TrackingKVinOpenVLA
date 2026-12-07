#!/usr/bin/env python3
"""Aggregate source-aligned replay and write the P2 offline gate report."""
from __future__ import annotations
import csv,hashlib,json,subprocess,sys,time
from pathlib import Path

HERE=Path(__file__).resolve();ROOT=HERE.parents[4]
OUT=ROOT/'experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse'

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read_csv(path):
 with open(path,newline='') as f:return list(csv.DictReader(f))
def atomic_json(path,obj):
 path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
 with tmp.open('w') as f:json.dump(obj,f,indent=2,sort_keys=True);f.write('\n');f.flush()
 tmp.replace(path)

def main():
 status=json.load(open(OUT/'RUN_STATUS.json'))
 if status.get('status')!='kv_replay_complete':raise RuntimeError(f"Replay not complete: {status}")
 subprocess.run([sys.executable,str(HERE.parent/'analyze_p2_kv_error.py')],check=True)
 cal=json.load(open(OUT/'temporal_gate_calibration.json'))
 if cal.get('trajectory_count')!=9 or cal.get('source_map_exact_frames')!=cal.get('source_map_total_frames'):
  raise RuntimeError('Replay coverage/source-map validation failed')
 if cal.get('reused_source_target_pairs',0)<1:raise RuntimeError('No reused source-target observations were measured')
 rows=read_csv(OUT/'kv_error_prediction_metrics.csv')
 threshold_rows=read_csv(OUT/'temporal_gate_threshold_metrics.csv')
 chosen=cal['selected_offline_candidate'];validation=json.load(open(OUT/'kv_replay_validation.json'))
 report=[
 '# P2 — Source-aligned temporal K/V replay', '',
 f"Status: **offline replay and exploratory gate calibration complete**. This is not closed-loop policy evaluation.", '',
 '## Data and replay fidelity','',
 f"- Historical E3 trajectories: {cal['trajectory_count']}/9; sampled targets: {cal['target_observations']}/54.",
 f"- Reused source-target token pairs measured: {cal['reused_source_target_pairs']:,}.",
 f"- Exact source-step map: {cal['source_map_exact_frames']}/{cal['source_map_total_frames']} frames.",
 f"- Exact replayed action-token sequences: {cal['action_token_exact_frames']}/{cal['action_token_total_frames']} frames (replay fidelity only; not counterfactual gate agreement).", '',
 'Each selected trajectory was reconstructed from the exact saved policy RGB and logged fresh masks. For each reused token, the report separates historical context error `stored_K/V(s) − Fresh_K/V(s)` from temporal change `Fresh_K/V(s) − Fresh_K/V(t)`, and verifies the additive decomposition. The source map must exactly match the recorded per-token source steps. No actions were applied to a simulator.', '',
 '## Feature-space prediction','',
 '| Feature | Mean cosine | Spearman: drift vs total K/V error | Spearman: drift vs temporal K/V error | AUC for top-decile total error |',
 '|---|---:|---:|---:|---:|']
 for r in rows:
  def fmt(x):return 'NA' if x in ('',None,'None') else f'{float(x):.4f}'
  report.append(f"| {r['feature_space']} | {fmt(r['source_cosine_mean'])} | {fmt(r['spearman_drift_total_kv_error'])} | {fmt(r['spearman_drift_temporal_kv_error'])} | {fmt(r['auc_drift_top_decile_total_kv_error'])} |")
 report += ['', '## Frozen offline gate candidate','',
 f"- Selected feature: **{chosen['feature_space']}**.",
 f"- Cosine threshold: **{float(chosen['similarity_threshold']):.3f}**.",
 f"- High-error rejection recall: {float(chosen['high_error_rejection_recall']):.3f}.",
 f"- Retained historical reuse candidates: {float(chosen['candidate_reuse_retention']):.3f}.",
 f"- Selection rule: {cal['selection_rule']}", '',
 'The gate refreshes a current semantic/gripper background token when its cosine similarity to the visual feature stored at that token’s actual K/V source step is below the selected threshold. It does not use only the immediately preceding frame. Existing attention ranking and BG-streak-5 semantics remain unchanged. This candidate must be implemented and validated before any policy episode.', '',
 '## Limitations','',
 '- Only the nine historical regression scenarios were available for calibration. This is not independent development or held-out evidence; later closed-loop comparisons on these same scenarios are regression comparisons.',
 '- The “high error” label is the pooled upper decile of maximum K/V total relative-L2 error, a preregistered exploratory target rather than a deployment safety threshold.',
 '- Candidate thresholds were selected from the frozen grid {0.90, 0.95, 0.97, 0.98, 0.99, 0.995}; no optical flow, tracking, or simulator oracle enters the gate.',
 '- Offline feature drift does not prove action safety or closed-loop success. Counterfactual attention-output and action-logit effects are not inferred from K/V error alone.',
 '- P0 measured residual differences between selective and dense-substitution execution. This remains a confound for subsequent action comparisons and is described in the numerical-parity report.',
 '- P2 temporal-gate threshold calibration is not an independent test, and the nine-scenario comparison cannot establish generalization.', '',
 '## Artifacts','',
 '- `kv_replay_validation.json`: replay coverage, hashes, and validation scope.',
 '- `source_aligned_kv_token_errors.csv`: per reused token/source/target K/V decompositions and feature similarities.',
 '- `kv_error_prediction_metrics.csv`: correlation and AUC summary by candidate feature.',
 '- `temporal_gate_threshold_metrics.csv` and `temporal_gate_calibration.json`: fixed-grid operating points and preregistered selection.',
 '- `kv_replay_trajectory_summary.csv`: scenario-level replay fidelity.',
 '- Large native feature arrays remain in local ignored cache storage.', '',
 f"Replay-validation SHA-256: `{sha(OUT/'kv_replay_validation.json')}`.", '']
 (OUT/'SEMANTIC_TEMPORAL_REUSE_REPORT.md').write_text('\n'.join(report))
 atomic_json(OUT/'RUN_STATUS.json',{'status':'offline_gate_calibrated_regression_only','stage':'P2_offline_replay_and_gate_calibration',
   'trajectories':cal['trajectory_count'],'targets':cal['target_observations'],'token_pairs':cal['reused_source_target_pairs'],
   'candidate':chosen,'next_stage':'implement and validate temporal gate, then run the five-arm contemporaneous nine-scenario policy comparison',
   'updated_unix':time.time()})
 print(json.dumps({'status':'complete','report':str(OUT/'SEMANTIC_TEMPORAL_REUSE_REPORT.md'),'selected_candidate':chosen},indent=2))

if __name__=='__main__':main()
