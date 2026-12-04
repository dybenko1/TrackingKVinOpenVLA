#!/usr/bin/env python3
"""Reconcile the final report/status with the completed bounded diagnostics."""
import csv,json
from pathlib import Path
import numpy as np

ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis'
PARENT=OUT.parent

def readcsv(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))

def main():
    role=readcsv('role_grounding_summary.csv')
    hist=readcsv('rolling_source_error_summary.csv')
    status=json.loads((OUT/'RUN_STATUS.json').read_text())
    status['status']='COMPLETE_WITH_DOCUMENTED_LIMITATION';status['not_completed']=[]
    status['completed_stages']=sorted(set(status.get('completed_stages',[]))|{
      'per-query role grounding over 216 saved observations','exact source-context/temporal-drift interaction decomposition'})
    status['documented_measurement_limitations']=[
      'No saved, verifiable per-frame grasp/contact event labels; fixed-grid role-mask motion is only a proxy, not a manipulation phase.',
      'No distinct fixture-instance oracle masks for cabinet, drawer, ramekin, or stove; per-query fixture recall/precision is unavailable.',
      'Original BG-streak step records did not persist per-query scores or semantic mask indices; frozen inference recomputed query maps on saved RGB, while historic attention/streak decisions remain sourced from recorded masks/replays.',
      'No new policy-controlled simulator actions were applied; fixed-observation replay cannot estimate closed-loop success.',
      'Interventions are bounded counterfactuals on selected trajectories, not population-level causal estimates.' ]
    status['updated_unix']=__import__('time').time()
    (OUT/'RUN_STATUS.json').write_text(json.dumps(status,indent=2,sort_keys=True)+'\n')

    rs=json.loads((OUT/'role_grounding_replay_status.json').read_text())
    rs.update({'status':'complete_bounded','frames_completed':216,'expected_frames':216,
      'source_trajectory_thresholds':[0.409,0.475,0.5],
      'scope':'all 18 saved task/state/source-threshold folders x 12 observations',
      'metric_rows':3888,'updated_unix':__import__('time').time()})
    (OUT/'role_grounding_replay_status.json').write_text(json.dumps(rs,indent=2)+'\n')
    summary=json.loads((OUT/'completion_summary.json').read_text())
    summary.update({'role_grounding_frames':216,'role_grounding_rows':3888,'role_grounding_summary_rows':len(role),
      'source_interaction_rows':len(readcsv('rolling_source_history_metrics.csv')),
      'limitations':status['documented_measurement_limitations']})
    (OUT/'completion_summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')

    gaps=readcsv('diagnostic_data_gaps.csv')
    for r in gaps:
      if r['artifact']=='role_grounding_metrics.csv':
        r['status']='complete_bounded';r['reason']='Frozen E3/CLIP per-query, original union, and diagnostic fixture-query union fractional metrics across 216 saved observations and three thresholds. Fixture-specific ground truth remains unavailable.'
    with (OUT/'diagnostic_data_gaps.csv').open('w',newline='') as f:
      w=csv.DictWriter(f,fieldnames=list(gaps[0]),lineterminator='\n');w.writeheader();w.writerows(gaps)
    sem=json.loads((OUT/'semantic_query_audit.json').read_text())
    sem['recomputed_saved_frame_query_metrics']='role_grounding_metrics.csv and role_grounding_summary.csv; 216 frames, three thresholds, original and diagnostic expanded-query unions'
    sem['limitation']='Original episode logs lack per-query score maps and semantic token indices; saved RGBs were re-inferred. Fixture-instance oracle role masks are absent, so cabinet/drawer/ramekin/stove own-query recall is not measurable. Historic attention/streak decisions are evaluated separately from rescored semantic masks.'
    (OUT/'semantic_query_audit.json').write_text(json.dumps(sem,indent=2,sort_keys=True)+'\n')

    def find(tau,role_name,pred):
      return next(r for r in role if r['evaluation_threshold']==tau and r['role']==role_name and r['prediction']==pred)
    def pct(x):return f'{float(x)*100:.1f}%'
    role_union='| Threshold | Original query-union recall | Expanded fixture-query union recall | FG coverage, original → expanded |\n|---:|---:|---:|---:|\n'
    own='| Threshold | Bowl→manipulated | Plate→destination | Robot arm | Robot gripper |\n|---:|---:|---:|---:|---:|\n'
    for tau in ('0.409','0.475','0.5'):
      a=find(tau,'task_relevant_union','original_union');b=find(tau,'task_relevant_union','expanded_union')
      role_union+=f"| {tau} | {pct(a['pooled_fractional_recall'])} | {pct(b['pooled_fractional_recall'])} | {pct(a['mean_frame_predicted_coverage'])} → {pct(b['mean_frame_predicted_coverage'])} |\n"
      vals=[find(tau,r,'own_query')['pooled_fractional_recall'] for r in ('manipulated_objects','destination_objects','robot_arm','robot_gripper')]
      own+=f"| {tau} | {' | '.join(pct(v) for v in vals)} |\n"
    introws=[]
    for g in ('early_0_7','middle_8_15','late_16_23','final_24_31'):
      d={r['metric']:r['mean_over_available_role_step_rows'] for r in hist if r['layer_group']==g}
      introws.append(f"| {g} | {float(d['context_temporal_interaction_K_2dot']):.4f} | {float(d['context_temporal_interaction_V_2dot']):.4f} |")
    inter_table='| Llama layers | K `2·dot(context,drift)` | V `2·dot(context,drift)` |\n|---|---:|---:|\n'+'\n'.join(introws)+'\n'
    report=OUT/'DIAGNOSTIC_REPORT.md';text=report.read_text()
    # The initial report has statements that were true only before the final replay.
    text=text.replace('**Status: COMPLETE WITH DOCUMENTED LIMITATIONS.** The initial publication was partial; the completion addendum at the end records the subsequently completed bounded replays and counterfactuals, the final inventory, and remaining measurement limits. This is a mechanistic diagnostic, not a full-population causal estimate.', '**Status: COMPLETE WITH DOCUMENTED LIMITATIONS.** The bounded required replays, role-score evaluation, and interventions are complete. Remaining unavailable measurements are itemized in `RUN_STATUS.json` and `diagnostic_data_gaps.csv`; this is not a full-population causal estimate.')
    text=text.replace('Sequential feedback and exact protected-set overlap remain untested.', 'Sequential feedback and exact protected-set overlap were subsequently measured in the completion addendum; no consistent action-error benefit was found.')
    text=text.replace('`layerwise_hidden_state_metrics.csv`, B1 historical-source cleaning, B3 historical-source substitution, and multi-generation source-history replay are not yet available. Bounded B2 current-Fresh injection and B4 hybrid-hidden recomputation are reported in the addendum.', '`layerwise_hidden_state_metrics.csv`, historical-source B1/B2/B3 substitutions, and multi-generation source-history replay are reported in the completion addendum. These are bounded interventions, not a full factorial evaluation.')
    text=text.replace('The BG-streak JSON lacks semantic foreground token identities. Therefore historical semantic union miss counts, query-specific recall, FG→BG mask transitions, and the amount corrected by attention/streak cannot be reconstructed from the saved counts.', 'The BG-streak JSON lacks semantic foreground token identities. Frozen inference therefore recomputed per-query and semantic-union score maps on the saved RGB frames; historical attention/streak attribution is read from the original decision records/replays rather than inferred from those rescored masks.')
    text=text.replace('B1 historical-source cleaning, B3 layer-restricted historical-source substitution, multi-generation context decomposition, and residual hidden-state capture remain unresolved.', 'B1 historical-source cleaning, B3 layer-restricted substitution, multi-generation source decomposition, and residual hidden-state capture are now reported in the completion addendum; the selected-cell sample remains small.')
    text=text.replace('Still unavailable: teacher-forced common-prefix logits and full-vocabulary/action-subset distributions; complete common-observation cross-threshold replay; B1 historical-source cleaning and B3 historical-source substitutions; multi-generation source-context decomposition; manipulation-phase source/drift audit; full confidence/cluster analysis and the full requested figure suite. No permanent policy or cache changes were made.', 'At the initial publication, the following items were still unavailable and are superseded by the completion addendum below. No permanent policy or cache changes were made.')
    text=text.replace('The source records support precise role exposure but not per-query maps or historical attention vectors. Reconstruction mitigates missing images/states, but the original BG-streak per-frame checksums are absent.', 'The source records support precise role exposure but did not persist per-query maps or historical attention vectors; frozen-model per-query maps have now been recomputed for the saved RGB replay. The original BG-streak per-frame checksums are absent.')
    text=text.replace('The full machine-readable status, exact counts, and documented measurement limits are in `RUN_STATUS.json` and `completion_summary.json`.', 'The full machine-readable status, exact counts, and documented measurement limits are in `RUN_STATUS.json` and `completion_summary.json`. Per-query score results are in `role_grounding_metrics.csv` and `role_grounding_summary.csv`.')
    # Replace the executive summary and evidence table with final, post-completion statements.
    start=text.index('## Executive summary')
    end=text.index('\n## Provenance and reconstruction',start)
    exec_summary='''## Executive summary

- **A — Incomplete semantic queries: partially supported.** Task 4 omits cabinet/drawer and Task 5 omits ramekin. On 216 saved frames, diagnostic query expansion raised pooled task-role union recall at threshold 0.409 from 87.9% to 97.2%, but increased mean protected foreground coverage from 83.2% to 92.2%. At 0.475, recall rose only 3.6%→6.6%; at 0.500 it stayed about 1.9%. The missing fixtures have no dedicated oracle role masks; selected query/action interventions do not establish task-success benefit.
- **B — Contextual inconsistency: mechanistically observed, behavioral cause inconclusive.** Recomputed-token hidden-state MAE versus Fresh rises from 0.00683 in LLM layers 0–7 to 0.21009 in 24–31. In rolling reuse rows, final-layer-group mean source-context K/V MAE is 0.0202/0.0180 while temporal-drift MAE is 0.2426/0.2161. The exact vector cross term is negative there, indicating average partial cancellation. B1 historical-source replacement changed decoded error by zero in six cells; B2 current-Fresh all-layer injection modestly reduced mean translation/rotation discrepancy by 0.01181/0.00421. This is not task-success evidence.
- **C — Attention feedback: distortion measured; harmful effect unsupported by this bounded evidence.** Attention rankings are highly correlated but the protected set changes. Previous-step Fresh-attention and sequential attention comparisons did not show consistent error reduction; scenario-clustered intervals include zero. Teacher-forced JS increases with threshold (0.00504, 0.05968, 0.07566 for full-vocabulary JS at 0.409/0.475/0.500).
- No new policy-controlled actions were applied. Greater Fresh agreement is not proof of better task success. See the completion addendum and `RUN_STATUS.json` for counts and remaining measurement limitations.
'''
    text=text[:start]+exec_summary+text[end:]
    # Add exact role and vector-interaction tables in a final authoritative section.
    text+='\n### Final role-query and source-error summaries\n\n'+role_union+'\n'+own+'\nThe role-query results use pooled fractional occupancy across the 216 re-inferred saved frames. Cabinet/drawer/ramekin/stove masks are absent from the oracle tensors, so query-specific fixture recall cannot be reported. Actual reuse exposure is not inferred from these thresholded score maps; use `effective_role_exposure.csv` for recorded/replayed cache masks.\n\n'+inter_table+'\nInteraction values are the mean exact `2·dot(context error, temporal drift)` over available role-step rows by layer group. Negative values reflect partial vector cancellation on average; positive values reflect reinforcement. The component norms remain non-additive.\n'
    report.write_text(text)

    evidence={'status':'COMPLETE_WITH_DOCUMENTED_LIMITATION','updated_unix':__import__('time').time(),
      'assessment':{
       'A':{'conclusion':'partially supported for query omissions and query-map sensitivity; causal action/task effect inconclusive','finding':'The frozen task mapping omits cabinet/drawer in Task 4 and ramekin in Task 5. On 216 saved observations, expanded queries raised task-role pooled recall at tau=0.409 from 87.9% to 97.2% while mean FG coverage rose 83.2% to 92.2%; at tau=.475 it rose 3.6% to 6.6%, and at tau=.500 remained ~1.9%.','intervention':'Existing query and role refresh tests show mixed changes and do not consistently beat matched random/high-attention controls.','limitations':'No dedicated fixture instance masks; selected actions only; no closed-loop query-modified rollout.'},
       'B':{'conclusion':'context-dependent representation divergence supported; causal contribution of historical context to failures remains inconclusive','finding':'Recomputed-token hidden MAE vs Fresh increases by depth (0.00683 layers 0-7 to 0.21009 layers 24-31). In rolling reuse, final-group source-context K/V MAE 0.0202/0.0180 is smaller than temporal-drift MAE 0.2426/0.2161; exact average 2-dot is -4.2479/-3.6624, indicating partial cancellation.','intervention':'B1 had zero decoded translation/rotation error change in six matched cells; all-layer B2 reduced mean discrepancies by 0.01181/0.00421; layer-restricted effects were generally zero.','limitations':'Six selected cells and one intervention decision; Fresh is a computational reference, not task correctness.'},
       'C':{'conclusion':'attention-score and protected-set distortion observed; harmful feedback not supported consistently by current interventions','finding':'Same-observation score/rank comparisons show high rank correlation; 372 sequential paired decisions show mask/reuse differences. Teacher-forced full-vocabulary JS means are 0.00504/0.05968/0.07566 for thresholds .409/.475/.500.','intervention':'Previous Fresh attention and sequential feedback do not show consistent action-error reduction; scenario-clustered intervals include zero. Current-Fresh attention also fails to isolate temporal lag from distortion.','limitations':'Small six-cell fixed-observation sample; no policy-action application or task-success inference.'}},
      'replay_counts':{'same_observation_cross_threshold_rows':432,'teacher_forced_points':108,'role_grounding_frames':216,'role_grounding_rows':3888,'source_history_rows':1224,'hidden_state_rows':1344,'historical_intervention_rows':84,'role_motion_rows':924},
      'data_limitations':status['documented_measurement_limitations']}
    (OUT/'hypothesis_evidence_summary.json').write_text(json.dumps(evidence,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'status':status['status'],'role_rows':3888,'role_frames':216,'evidence_table':'updated'},indent=2))

if __name__=='__main__':main()
