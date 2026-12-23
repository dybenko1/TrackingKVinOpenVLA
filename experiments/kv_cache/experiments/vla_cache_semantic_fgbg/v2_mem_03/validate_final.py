#!/usr/bin/env python3
"""Cross-workstream final validation for MEM-03 compact products."""
import argparse,csv,json,hashlib
from pathlib import Path

def read(p):return json.loads(p.read_text())
def sha256(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();r=a.root;errors=[];checks={}
 partition=read(r/'partition_manifest.json');tasks=partition['tasks'];cal={(x['suite'],x['task_id']) for x in tasks if x['partition']=='calibration'};ass={(x['suite'],x['task_id']) for x in tasks if x['partition']=='assessment'}
 g=r.parent/'v2_gen_01';checks['partition']={'task_count':len(tasks),'episode_count':sum(len(x['episode_ids']) for x in tasks),'calibration_tasks':len(cal),'assessment_tasks':len(ass),'no_task_overlap':not bool(cal&ass),'five_per_suite_each':all(sum(x['suite']==s and x['partition']==q for x in tasks)==5 for s in {x['suite'] for x in tasks} for q in ('calibration','assessment')),'scenario_results_sha256_match':sha256(g/'scenario_results.csv')==partition['source_scenario_sha256'],'overlap_sha256_match':sha256(g/'data_overlap_audit.json')==partition['source_overlap_sha256']}
 if not checks['partition']['no_task_overlap'] or len(cal)!=20 or len(ass)!=20 or checks['partition']['episode_count']!=200 or not checks['partition']['scenario_results_sha256_match'] or not checks['partition']['overlap_sha256_match']:errors.append('partition integrity')
 # A
 static=list(csv.DictReader((r/'static_summary.csv'/'static_threshold_summary.csv').open()))
 selection=read(r/'static_summary.csv'/'static_calibration_selection.json')
 checks['A']={'summary_rows':len(static),'selected_streak':selection.get('selected_threshold'),'calibration_selection_frozen':selection.get('selected_threshold')==1}
 if not static or selection.get('selected_threshold')!=1:errors.append('MEM-03A incomplete or selected rule mismatch')
 # B
 b=read(r/'grouping_validation.json');checks['B']={'valid':b.get('valid'),'rows':b.get('rows'),'expected_rows':7200,'one_by_one_collateral_zero':b.get('one_by_one_collateral_invalidation_zero')}
 if not b.get('valid') or b.get('rows')!=7200:errors.append('MEM-03B validation')
 # C
 cp=r/'mem03c_smoke2'/'mem03c_validation.json';cs=r/'mem03c_smoke2'/'mem03c_summary_validation.json'
 if not cp.exists():errors.append('MEM-03C final row validation missing')
 else:
  c=read(cp);checks['C']={'valid':c.get('valid'),'episodes':c.get('episodes'),'decisions':c.get('decisions'),'rows':c.get('output_rows'),'expected_rows':c.get('expected_output_rows_for_processed_decisions'),'invariant_failures':sum(int(c.get(k,0)) for k in ('baseline_processed_mismatch','keep_a_count_mismatch','keep_b_zero_mismatch','nesting_failures','protected_omission','source_age_mismatch_rows','source_step_mismatch_rows','b100_admission_mismatch','nonmonotonic_b_rows','invalid_steps'))}
  if c.get('episodes')!=200 or not c.get('valid'):errors.append('MEM-03C full corrected run did not validate')
  if cs.exists():
   s=read(cs);checks['C']['summary_valid']=s.get('valid');checks['C']['summary_errors']=s.get('errors')
   if not s.get('valid'):errors.append('MEM-03C summary validation')
  else:errors.append('MEM-03C summary validation missing')
  qv=r/'mem03c_smoke2'/'mem03c_episode_drift_quantiles.validation.json';sel=r/'mem03c_smoke2'/'mem03c_admission_selection.json'
  if qv.exists():
   q=read(qv);checks['C']['retained_row_p95_valid']=q.get('valid');checks['C']['retained_row_vectors_checked']=q.get('counterfactual_row_vectors_checked');
   if not q.get('valid'):errors.append('MEM-03C retained-row drift quantile parity')
  else:errors.append('MEM-03C retained-row drift quantile audit missing')
  if sel.exists():
   s=read(sel);checks['C']['keep_b_selected']=s.get('selected');checks['C']['selection_assessment_leakage']=s.get('assessment_was_used_for_selection');
   if s.get('assessment_was_used_for_selection'):errors.append('MEM-03C assessment used for selection')
  else:errors.append('MEM-03C frozen KEEP-B selection missing')
 # D
 d=read(r/'mem03d_corrected'/'mem03d_summary_validation.json');checks['D']={'valid':d.get('valid'),'rows':d.get('rows'),'expected_rows':d.get('expected_rows'),'n1_mismatches':d.get('n1_any_reconstruction_mismatches'),'scheduleless_classification':{'initial':200,'fallback':312,'other':0}}
 if not d.get('valid') or d.get('n1_any_reconstruction_mismatches')!=0:errors.append('MEM-03D validation')
 ep=r/'derived_exact_parity.json'
 if ep.exists():
  e=read(ep);checks['derived_exact_parity']={'valid':e.get('valid'),'episodes':e.get('episodes_validated'),'source_npz_rows':e.get('source_npz_rows_checked'),'array_elements':e.get('array_elements_compared')}
  if not e.get('valid'):errors.append('derived/source exact array parity')
 else:errors.append('full exact derived/source parity audit missing')
 tests=r/'unit_test_results.json'
 if tests.exists():
  t=read(tests);checks['unit_tests']=t
  if not t.get('valid'):errors.append('focused unit test suite')
 else:errors.append('unit test result manifest missing')
 checks['limits']=['No neural inference, actual counterfactual KV tensors/errors, measured GPU latency, or closed-loop success is produced.','Assessment is retrospective, not untouched validation.']
 result={'experiment':'V2-MEM-03','source_parent':'ca137163972a2f09eaf6bd36233c6df89b2fd494','checks':checks,'errors':errors,'valid':not errors}
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));
 if errors:raise SystemExit(1)
if __name__=='__main__':main()
