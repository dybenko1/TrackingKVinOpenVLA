#!/usr/bin/env python3
"""Select P3's matched P2 control by preregistered success/reuse/latency order."""
import json,time
from pathlib import Path
HERE=Path(__file__).resolve();ROOT=HERE.parents[4]
P2=ROOT/'experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse/policy_matrix'
P3=ROOT/'experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P3_block23_gripper_detector'
def main():
 status=json.load(open(P2/'RUN_STATUS.json'))
 if status.get('status')!='complete':raise RuntimeError('P2 policy matrix report is not complete')
 data=json.load(open(P2/'configuration_summary.json'))
 if data.get('status')!='complete':raise RuntimeError('P2 selective summary is incomplete')
 rows=[r for r in data['configs'] if r.get('episodes')==9]
 if len(rows)!=4:raise RuntimeError(f'Expected four complete selective reference arms, got {len(rows)}')
 chosen=sorted(rows,key=lambda r:(-int(r['successes']),-float(r['actual_reuse_all_decisions']),float(r['mean_end_to_end_latency_ms']),r['configuration']))[0]
 result={'status':'selected','selected_arm':chosen['configuration'],'selection_rule':'maximize success count; tie-break by actual reuse across all decisions; then lower end-to-end latency; then lexicographically ascending arm name',
  'scope':'nine-cell regression benchmark only; not independent generalization','candidate_summaries':rows,'selected_at_unix':time.time()}
 p=P3/'matched_reference_selection.json';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
