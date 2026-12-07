#!/usr/bin/env python3
"""Create a paired, scenario-level report for the P3 block23 detector swap."""
from __future__ import annotations
import csv,hashlib,json,statistics,time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve();ROOT=HERE.parents[4]
P2=ROOT/'experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse/policy_matrix'
P3=ROOT/'experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P3_block23_gripper_detector'
SWAP=P3/'policy_swap'

def load(path):return json.loads(Path(path).read_text())
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 status=load(SWAP/'RUN_STATUS.json')
 if status.get('status')!='complete_pending_report':raise RuntimeError(f'P3 swap incomplete: {status}')
 arm=status['matched_reference_arm'];detector_sha=status['detector_checkpoint_sha256']
 summary=load(P3/'detector_comparison.json')
 if not summary.get('passed_closed_loop_gate') or summary.get('new_checkpoint_sha256')!=detector_sha:
  raise RuntimeError('P3 detector acceptance gate or checkpoint identity mismatch')
 p2arm=P2/arm;newarm=SWAP/arm
 old_ep={p.stem:load(p) for p in (p2arm/'episodes').glob('task*_state*.json')}
 new_ep={p.stem:load(p) for p in (newarm/'episodes').glob('task*_state*.json')}
 if set(old_ep)!=set(new_ep) or len(new_ep)!=9:raise RuntimeError(f'Matched episodes missing: old={len(old_ep)}, new={len(new_ep)}')
 rows=[];episode_pairs=[]
 for key in sorted(new_ep):
  old,new=old_ep[key],new_ep[key]
  if old.get('status')!='complete' or new.get('status')!='complete':raise RuntimeError(f'Incomplete episode {key}')
  if old['task_id']!=new['task_id'] or old['state_id']!=new['state_id']:raise RuntimeError(f'Scenario mismatch {key}')
  om=np.mean([x['actual_reuse_coverage'] for x in old['records']]);nm=np.mean([x['actual_reuse_coverage'] for x in new['records']])
  ol=np.mean([x['policy_latency_ms'] for x in old['records']]);nl=np.mean([x['policy_latency_ms'] for x in new['records']])
  fallbacks=sum(bool(x.get('detector_fallback')) for x in new['records'])
  row={'scenario':key,'task_id':new['task_id'],'state_id':new['state_id'],'old_detector_success':bool(old['success']),
   'block23_detector_success':bool(new['success']),'success_changed':bool(old['success'])!=bool(new['success']),
   'old_detector_steps':int(old['steps']),'block23_detector_steps':int(new['steps']),
   'old_detector_mean_latency_ms':float(ol),'block23_detector_mean_latency_ms':float(nl),'paired_latency_delta_ms':float(nl-ol),
   'old_detector_reuse_fraction':float(om),'block23_detector_reuse_fraction':float(nm),'reuse_delta':float(nm-om),
   'block23_detector_fallback_decisions':fallbacks,'block23_detector_decisions':len(new['records'])}
  rows.append(row);episode_pairs.append((old,new))
 with (SWAP/'scenario_comparison.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 old_success=sum(r['old_detector_success'] for r in rows);new_success=sum(r['block23_detector_success'] for r in rows)
 old_reuse=statistics.mean(r['old_detector_reuse_fraction'] for r in rows);new_reuse=statistics.mean(r['block23_detector_reuse_fraction'] for r in rows)
 old_lat=statistics.mean(r['old_detector_mean_latency_ms'] for r in rows);new_lat=statistics.mean(r['block23_detector_mean_latency_ms'] for r in rows)
 fallback=sum(r['block23_detector_fallback_decisions'] for r in rows);decisions=sum(r['block23_detector_decisions'] for r in rows)
 result={'status':'complete','matched_reference_arm':arm,'scenarios':len(rows),'matched_scenario_cells':True,
  'old_detector_successes':old_success,'block23_detector_successes':new_success,'old_detector_mean_scenario_reuse':old_reuse,
  'block23_detector_mean_scenario_reuse':new_reuse,'old_detector_equal_scenario_mean_latency_ms':old_lat,
  'block23_detector_equal_scenario_mean_latency_ms':new_lat,'equal_scenario_paired_latency_delta_ms':statistics.mean(r['paired_latency_delta_ms'] for r in rows),
  'block23_detector_fallback_decisions':fallback,'block23_detector_total_decisions':decisions,
  'block23_detector_fallback_rate':fallback/decisions if decisions else None,
  'detector_comparability_gate_passed':True,'new_detector_checkpoint_sha256':detector_sha,
  'limitations':'The same nine regression cells are repeated, but closed-loop trajectories diverge between detector variants. These are matched scenario-level comparisons, not identical observations or an independent holdout. Timing instrumentation and container conditions are shared within the comparison; results are still specific to this Jetson/runtime.'}
 (SWAP/'summary.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
 lines=['# P3 — Native block-23 gripper detector substitution','',
  '**Status: completed matched regression comparison.** This changes only the gripper detector feature source/head. The semantic model, threshold, task-relevance fraction, temporal feature gate, BG-streak policy, OpenVLA weights and simulator configuration are inherited from the selected P2 arm.','',
  '## Detector validation','',
  f"- Selected development confidence threshold: `{summary['new_detector_dev_calibration']['threshold']:.6f}`.",
  f"- Held-out block-23 detector: {summary['block23_detector_heldout']['within_one_patch_accuracy']:.3%} within-one-patch center accuracy; {summary['block23_detector_heldout']['detection_rate']:.3%} accepted detections; median error {summary['block23_detector_heldout']['median_error_px']:.2f}px, P95 {summary['block23_detector_heldout']['p95_error_px']:.2f}px.",
  f"- Predeclared paired comparability gate: **passed**; checkpoint SHA-256 `{detector_sha}`.",
  '- The detector input is captured at the existing block-24 pre-hook, i.e. OpenVLA native block 23. It adds no DINO block or second backbone. The target dataset provides center points, not pixel-level gripper masks; full-area occupancy coverage is unavailable.','',
  '## Closed-loop comparison','',
  f"- P2 original detector arm `{arm}`: **{old_success}/9** success, {old_reuse:.2%} mean scenario reuse, {old_lat:.2f} ms equal-scenario mean decision latency.",
  f"- P3 native block-23 detector: **{new_success}/9** success, {new_reuse:.2%} mean scenario reuse, {new_lat:.2f} ms equal-scenario mean decision latency.",
  f"- Paired mean latency change: {result['equal_scenario_paired_latency_delta_ms']:+.2f} ms/decision; fallback {fallback}/{decisions} decisions ({result['block23_detector_fallback_rate']:.2%}).",'',
  '| Scenario | Original detector | Block-23 detector | Original steps | Block-23 steps | Reuse Δ | Latency Δ ms |','|---|---:|---:|---:|---:|---:|---:|']
 for r in rows:lines.append(f"| task{r['task_id']}/state{r['state_id']} | {'success' if r['old_detector_success'] else 'fail'} | {'success' if r['block23_detector_success'] else 'fail'} | {r['old_detector_steps']} | {r['block23_detector_steps']} | {r['reuse_delta']:+.2%} | {r['paired_latency_delta_ms']:+.2f} |")
 lines += ['', '## Interpretation','',
  '- The paired unit is task/state/seed, not an identical trajectory: a changed detector can change actions and subsequent observations.',
  '- The table compares one selected P2 arm against its P2 episode records. It does not establish generalization beyond the nine regression cells.',
  '- Detector latency is reported separately in `detector_comparison.json`; full policy latency includes all sidecar work. Reuse is not evidence of speedup by itself.',
  '', '## Artifacts','',
  '- `scenario_comparison.csv` contains paired scenario outcomes and latency/reuse deltas.',
  '- `../detector_comparison.json` contains held-out detector metrics, confidence calibration, parameter count, checkpoint size and head-only latency.',
  '- `../paired_heldout_overlays/` contains deterministic held-out RGB coordinate overlays.',
  f"- P3 detector checkpoint path (local only): `{summary['new_checkpoint_path']}`.",
  f"- Comparison CSV SHA-256: `{sha(SWAP/'scenario_comparison.csv')}`.",
  '', '']
 (SWAP/'BLOCK23_DETECTOR_SWAP_REPORT.md').write_text('\n'.join(lines))
 result.update({'report':'BLOCK23_DETECTOR_SWAP_REPORT.md','scenario_csv_sha256':sha(SWAP/'scenario_comparison.csv'),'updated_unix':time.time()})
 (SWAP/'RUN_STATUS.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
