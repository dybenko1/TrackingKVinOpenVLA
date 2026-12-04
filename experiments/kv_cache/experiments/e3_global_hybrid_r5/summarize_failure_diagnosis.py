#!/usr/bin/env python3
"""Create compact, provenance-aware outputs from saved failure diagnostics."""
import csv, hashlib, json, math, statistics, subprocess, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis'
BASE=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5'

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def readj(p):return json.loads(Path(p).read_text())
def write_csv(name,rows):
    p=OUT/name
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def write_json(name,obj):
    p=OUT/name;p.write_text(json.dumps(obj,indent=2,sort_keys=True,default=str)+'\n')

inv=readj(OUT/'artifact_inventory.json')
recon_path=OUT/'reconstruction_validation_corrected.json'
recon=readj(recon_path if recon_path.exists() else OUT/'reconstruction_validation.json')
smoke=readj(OUT/'rolling_dense_reference_validation.json')
case_status=OUT/'rolling_cases_status.json'
case_state=readj(case_status) if case_status.exists() else {'status':'not_started','completed':0,'total':18}
cases=[]
for p in sorted((OUT/'rolling_cases').glob('task*_state*/tau_*.json')) if (OUT/'rolling_cases').exists() else []:
    d=readj(p);cases.append(d)
action_rows=[];attention_rows=[];layer_rows=[];source_rows=[];cross_rows=[]
for d in cases:
    sc=d.get('scenario','');
    action_rows.append({'scenario':sc,'status':d.get('status'),'fresh_tokens':d.get('fresh_token_count'),'reused_tokens':d.get('reused_token_count'),
        'selective_matches_dense_substitute_tokens':d.get('action_token_ids_equal'),
        'selective_matches_fresh_action_tokens':d.get('selective_vs_fresh_action_tokens_equal'),
        'max_logit_abs_delta_selective_vs_fresh':d.get('selective_vs_fresh_max_logit_abs_delta'),
        'mean_kl_fresh_to_selective':d.get('selective_vs_fresh_logit_distribution',{}).get('forward_kl_fresh_to_hybrid_mean'),
        'mean_kl_selective_to_fresh':d.get('selective_vs_fresh_logit_distribution',{}).get('forward_kl_hybrid_to_fresh_mean'),
        'js_divergence':d.get('selective_vs_fresh_logit_distribution',{}).get('jensen_shannon_mean'),
        'b2_matches_fresh_tokens':d.get('b2_current_fresh_kv_substitution_action_tokens_equal'),
        'b2_max_logit_delta_vs_fresh':d.get('b2_vs_fresh_max_logit_abs_delta'),
        'b2_max_logit_delta_vs_selective':d.get('b2_vs_selective_max_logit_abs_delta'),
        'role_action_dimension_deltas':json.dumps(d.get('policy_action_delta_by_dimension'))})
    att=d.get('fresh_attention_vs_assembled_attention',{})
    attention_rows.append({'scenario':sc,**att})
    for condition,metrics in d.get('attention_qk_cross_counterfactuals',{}).items():
        cross_rows.append({'scenario':sc,'condition':condition,**metrics})
    for r in d.get('layerwise_fresh_vs_hybrid_kv_metrics',[]):
        layer_rows.append({'scenario':sc,**r})
    source_rows.append({'scenario':sc,'source_content_unchanged':d.get('source_content_unchanged'),
        'source_signature_unchanged':d.get('source_signature_unchanged'),'all_32_layers':d.get('all_32_layers'),
        'selective_dense_max_abs_k':max((x.get('max_abs_k',0) for x in d.get('layer_cache_comparisons',[])),default=None),
        'selective_dense_max_abs_v':max((x.get('max_abs_v',0) for x in d.get('layer_cache_comparisons',[])),default=None),
        'k_rows_projected_per_layer':d.get('k_rows_projected_per_layer'),'v_rows_projected_per_layer':d.get('v_rows_projected_per_layer'),
        'q_rows_projected_per_layer':d.get('q_rows_projected_per_layer'),'peak_cuda_allocated_bytes':d.get('peak_cuda_allocated_bytes'),
        'wall_time_seconds':d.get('wall_time_seconds')})
write_csv('action_divergence_metrics.csv',action_rows)
write_csv('attention_distortion_metrics.csv',attention_rows)
write_csv('layerwise_kv_error_metrics.csv',layer_rows)
write_csv('recomputed_token_context_error.csv',[r for r in layer_rows if r['group']=='recomputed'])
write_csv('temporal_context_error_decomposition.csv',layer_rows)
write_csv('rolling_dense_equivalence_metrics.csv',source_rows)
write_csv('attention_qk_counterfactual_metrics.csv',cross_rows)
manifest_rows=[]
for tau,root in {'0.409':BASE/'bg_streak5','0.475':BASE/'bg_streak5/threshold_sweep/threshold_0p475','0.500':BASE/'bg_streak5/threshold_sweep/threshold_0p500'}.items():
    for tid,sid in ((4,0),(4,1),(4,2),(7,2),(7,0),(5,2)):
        recs=readj(root/f'episodes/task{tid}_state{sid}.json').get('records',[])
        cap=OUT/f'reconstructed/tau_{tau.replace(".","p")}/task{tid}_state{sid}/manifest.json'
        metadata=readj(cap).get('records',[]) if cap.exists() else []
        for step,label in ((0,'initial full-refresh reference'),(1,'first selective reuse decision'),(2,'attention-after-reuse decision')):
            if step>=len(recs) or step>=len(metadata):continue
            manifest_rows.append({'threshold':tau,'task_id':tid,'state_id':sid,'step':step,'selection_rule':label,
                'recorded_reused_count':recs[step].get('actual_reused_tokens'),'recorded_fresh_count':recs[step].get('fresh_union_count'),
                'rgb_sha256':metadata[step].get('rgb_sha256'),'sim_state_sha256':metadata[step].get('sim_state_sha256'),
                'source_action_token_ids':json.dumps(recs[step].get('action_token_ids'))})
write_csv('diagnostic_frame_manifest.csv',manifest_rows)
intervention_rows=[]
attention_root=OUT/'attention_interventions'
if attention_root.exists():
    for p in sorted(attention_root.glob('task*_state*/tau_*/results.json')):
        d=readj(p)
        for r in d.get('results',[]):
            intervention_rows.append({**{k:d.get(k) for k in ('scenario','current_fg_count','bg_streak_due_count','saved_C0_matches_formula')},**r})
write_csv('attention_intervention_metrics.csv',intervention_rows)
query_path=OUT/'query_intervention_metrics.csv'
query_rows=list(csv.DictReader(query_path.open())) if query_path.exists() else []
replay_path=OUT/'replay_determinism_validation.json'
replay=readj(replay_path) if replay_path.exists() else {'status':'not_run','episodes':[]}

try:
    head=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
except Exception:head=inv.get('reference_head','unknown')
srcs=[ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5/e3_bg_streak5.py',
      ROOT/'experiments/kv_cache/experiments/adaptive_hybrid_kv_runner.py',
      ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5/run.py',
      ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5/failure_diagnosis.py',
      ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5/rolling_reference_smoke.py',
      ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5/run_bounded_rolling_cases.py',
      ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5/run_attention_intervention_matrix.py',
      ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5/run_remaining_diagnostics.py',
      ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5/finalize_failure_diagnosis.py',
      ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5/query_mask_interventions.py',
      ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5/validate_recorded_replay.py',
      ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5/summarize_failure_diagnosis.py',
      ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5/make_failure_gallery.py',
      ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5/plot_failure_diagnosis.py',
      ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5/sequential_attention_feedback.py',
      ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5/summarize_sequential_attention.py',
      ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5/run_role_query_action_interventions.py',
      ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5/augment_mechanistic_report.py',
      ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5/finalize_mechanistic_diagnosis.py',
      ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5/run_layerwise_context_interventions.py']
write_json('diagnostic_configuration.json',{
    'status':'PARTIAL_DIAGNOSTIC','reference_worktree_head':head,
    'published_parent_commits':inv.get('published_parent_commits'),
    'thresholds':[.409,.475,.500],'task_state_cells':[[4,0],[4,1],[4,2],[7,2],[7,0],[5,2]],
    'model_weights':'Frozen E3 epoch-26 block-24 + projection, OpenVLA revision 962318cec55ac10993ff0f5f43eda9a270b4c873',
    'policy':'recorded-action reconstruction only; no new simulator policy actions/rollouts',
    'bounded_counterfactual':'step-0 fresh prefill then step-1 selective mask from recorded episode; one cell per threshold/scenario',
    'attention':'layer 15, original SDPA path; sidecar compares selective assembled Q/K against current-observation Fresh Q/K',
    'dense_reference':'all K/V projection rows computed, then exact recorded reused source rows substituted; same mask and current observation',
    'thresholds/model/production policy unchanged':True,
    'known_missing':'A query and role-targeted interventions; B sequential layer-restricted/source interventions; C QK cross-combinations and attention C0-C3/sequential feedback; gallery and paired random controls',
    'software_runtime':'existing frozen container runtime; Transformers 4.49.0/tokenizers 0.21.0 was reported by runtime, while historical model metadata expected 4.40.1/0.19.1'})
write_json('run_fingerprints.json',{
    'worktree_head':head,'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in srcs if p.exists()},
    'checkpoint_sha256':{'e3_global_block_mlp':'7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4',
      'openvla_revision':'962318cec55ac10993ff0f5f43eda9a270b4c873'},
    'episode_source_sha256':{f"{d['threshold']}/task{d['task_id']}/state{d['state_id']}":d.get('source_sha256',d.get('source_record_sha256')) for d in recon.get('episodes',[]) if d.get('source_sha256',d.get('source_record_sha256'))},
    'reconstructed_rgb_sequence_sha256':{f"{d['threshold']}/task{d['task_id']}/state{d['state_id']}":d.get('rgb_sequence_sha256',d.get('sequence_hash')) for d in recon.get('episodes',[]) if d.get('rgb_sequence_sha256',d.get('sequence_hash'))},
    'rolling_case_count':len(cases),'generated_unix':time.time()})

# A machine-readable evidence table deliberately marks unavailable interventions.
evidence=[
 {'hypothesis':'A','conclusion':'partially supported observationally; intervention inconclusive','verified':'Task 4 omits cabinet/drawer; Task 5 omits ramekin; actual reused oracle role occupancy exists.','intervention':'not run','limitation':'semantic token masks and own-query score maps were not in source episode records; no query-addition or role-targeted randomized intervention'},
 {'hypothesis':'B','conclusion':'mechanistic association observed; action-level cause inconclusive','verified':'age-zero recomputed K/V diverges from fully Fresh after layer 0 and the difference grows with depth, consistent with context inherited from selective earlier layers.','intervention':'the current-Fresh K/V reference returns Fresh logits, but this is expected from the full-Fresh source and is not an isolated causal intervention','limitation':'no layer-restricted B1/B3/B4 or multi-generation source-context decomposition; first reuse source came from Fresh prefill'},
 {'hypothesis':'C','conclusion':'attention distortion observed; harmful feedback unproven','verified':'layer-15 assembled attention differs from current-observation Fresh attention; rankings remain highly correlated in bounded pair tests.','intervention':'not run','limitation':'no previous-Fresh attention, Q/K cross-combinations, mask overlap, C0-C3 or sequential attention-feedback control'},
]
if intervention_rows:
    evidence[2]['intervention']=f"C0/C1/C2 and matched random budgets measured on {len(set(r.get('scenario') for r in intervention_rows))} fixed observation cells"
if query_rows:
    evidence[0]['intervention']=f"frozen score/mask query variants measured on {len(query_rows)} rows; no query-conditioned policy intervention"
write_json('hypothesis_evidence_summary.json',{'status':'partial','evidence':evidence,'rolling_case_worker':case_state,
    'attention_intervention_rows':len(intervention_rows),'query_mask_intervention_rows':len(query_rows),
    'recorded_action_replay_validation':replay.get('counts',{'status':replay.get('status')})})
write_json('RUN_STATUS.json',{'status':'PARTIAL_DIAGNOSTIC','completed_stages':['artifact inventory','recorded-action replay reconstruction (18/18)','oracle role exposure analysis','single-scenario rolling selective-vs-dense equivalence smoke','bounded one-step counterfactual matrix' if len(cases)==18 else 'bounded one-step counterfactual matrix in progress'],
    'rolling_case_worker':case_state,'counterfactual_cases_completed':len(cases),'counterfactual_cases_expected':18,
    'recorded_action_replay':replay.get('counts',{'status':replay.get('status')}),
    'query_score_map_variant_rows':len(query_rows),'attention_single_decision_intervention_rows':len(intervention_rows),
    'not_completed':['common-observation sequential policy replay with teacher-forced logits and decoded action comparison',
      'query-conditioned action tests and oracle role refresh versus budget-matched random/high-attention controls',
      'B1/B3/B4 and layer-restricted substitutions; multi-generation source/context decomposition',
      'exact attention protection-set overlap/replacement accounting and sequential Fresh-attention feedback replay',
      'clustered uncertainty estimates and full requested visualization suite','parent-report addendum and remote publication'],
    'updated_unix':time.time()})
gaps=[
 {'artifact':'common_sequence_replay_metrics.csv','status':'unavailable','reason':'No multi-step inference replay was run for each configuration on a shared fixed observation sequence; saved trajectories are configuration-specific.'},
 {'artifact':'first_divergence_summary.csv','status':'unavailable','reason':'Original episodes record tokens but cross-configuration observations diverge after environment actions; no paired common-observation action replay.'},
 {'artifact':'role_grounding_metrics.csv','status':'unavailable','reason':'Historical BG-streak records lack per-query score maps and semantic token identities; role reuse exposure is available separately.'},
 {'artifact':'oracle_role_refresh_interventions.csv','status':'unavailable','reason':'No role-targeted action intervention or budget-matched random/high-attention recomputation experiment was run.'},
 {'artifact':'layerwise_hidden_state_metrics.csv','status':'unavailable','reason':'Diagnostic harness captured layerwise projected K/V but not the full hidden-state sequence.'},
 {'artifact':'source_and_layer_intervention_metrics.csv','status':'unavailable','reason':'No B1/B3/B4, historical-source injection, or layer-restricted recomputation interventions were executed.'},
 {'artifact':'rolling_source_history_metrics.csv','status':'unavailable','reason':'The dense-reference matrix tests only the first reuse step after a Fresh source; no multi-generation source history was replayed.'},
 {'artifact':'attention_protection_overlap.csv','status':'unavailable','reason':'No downstream sequential protection-set overlap was calculated across the selected cases.'},
 {'artifact':'attention_qk_counterfactual_metrics.csv','status':'available' if cross_rows else 'unavailable','reason':'Four Q/K combinations use captured RoPE-applied tensors and the same causal mask; sampled one-step cells only.'},
 {'artifact':'sequential_attention_feedback_metrics.csv','status':'unavailable','reason':'No separate sequential Fresh-attention cache trajectory was executed.'},
 {'artifact':'matched_random_control_metrics.csv','status':'available' if intervention_rows else 'unavailable','reason':'Matched random protection rows are included in attention_intervention_metrics.csv where that bounded stage completed; no role-targeted random controls.'},
 {'artifact':'visual_gallery/README.md','status':'available','reason':'Six RGB/role/reuse overlays; no semantic heatmaps were reconstructed.'},
]
write_csv('diagnostic_data_gaps.csv',gaps)
print(json.dumps({'cases':len(cases),'status':case_state.get('status'),'action_rows':len(action_rows),'layer_rows':len(layer_rows)}))

# The report distinguishes observed records from interventions that were not run.
role_summary=list(csv.DictReader((OUT/'scenario_role_exposure_summary.csv').open()))
role_means={}
for tau in ('0.409','0.475','0.500'):
    role_means[tau]={}
    for role in ('manipulated_objects','destination_objects','robot_arm','robot_gripper','robot_mount'):
        vals=[float(r['pooled_reuse_exposure']) for r in role_summary if r['threshold']==tau and r['role']==role and r['pooled_reuse_exposure']]
        role_means[tau][role]=sum(vals)/len(vals) if vals else None
outcomes=[]
threshold_roots={'0.409':BASE/'bg_streak5','0.475':BASE/'bg_streak5/threshold_sweep/threshold_0p475','0.500':BASE/'bg_streak5/threshold_sweep/threshold_0p500'}
for tau,root in threshold_roots.items():
    for tid,sid in ((4,0),(4,1),(4,2),(7,2),(7,0),(5,2)):
        d=readj(root/f'episodes/task{tid}_state{sid}.json')
        outcomes.append({'threshold':tau,'task':tid,'state':sid,'success':bool(d.get('success')),'steps':len(d.get('records',[])),
            'actual_reuse_mean':sum(float(r.get('actual_reuse_coverage',0)) for r in d.get('records',[]))/max(len(d.get('records',[])),1)})
write_csv('selected_scenario_outcomes.csv',outcomes)
status='PARTIAL — requested causal diagnostic stages remain outstanding'
body=[]
body += ['# Mechanistic Diagnosis of Selective Visual KV Reuse Failures','',f'**Status: {status}.** This report publishes the completed artifact recovery, deterministic recorded-action reconstructions, oracle-role reuse exposure, and bounded one-step dense-reference/counterfactual evidence. It is not a completed A/B/C causal investigation.','',
    '## Executive summary','',
    '- **A — Query omissions:** the frozen prompts omit “wooden cabinet,” “drawer,” and “ramekin.” Adding cabinet/drawer phrases changes 40–60 predicted foreground cells on the selected Task 4 frame, with 36–56 newly protected cells overlapping baseline reuse; most changed cells have no overlap with the available role labels, and those labels contain no cabinet/drawer instance class. Ramekin changed no cell in the one selected Task 5 frame. This establishes query-map sensitivity, not better role grounding or action behavior.','',
    '- **B — Contextual inconsistency:** across bounded fixed observations, age-zero recomputed K/V depart progressively from fully Fresh projections in deeper layers, consistent with inherited hidden-state context from reused K/V. The logged “current Fresh K/V substitution” is an oracle full-Fresh cache reference: its exact Fresh-logit match is expected and is not an isolated causal intervention. The first reuse step starts from a fully Fresh source, so this dataset cannot establish multi-generation context accumulation or historical source-context error.','',
    '- **C — Attention feedback:** the 18-cell score audit shows highly correlated Fresh/assembled rankings, while the 12-cell single-decision test shows threshold-dependent effects. Previous Fresh attention reduced mean decoded translation/rotation error at 0.500 but increased translation error at 0.475; current Fresh attention did not consistently help. Matched random swaps also do not establish a robust advantage. The tested attention variants kept the reuse count fixed. Sequential feedback and exact protected-set overlap remain untested.','',
    '- No finding establishes that more agreement with Fresh improves task success. These are frozen-observation computational diagnostics, not new closed-loop policy evaluations.','',
    '## Provenance and reconstruction','',
    f'- Worktree reference HEAD: `{inv.get("reference_head")}`. Parent published commits: four-arm R5 `{inv.get("published_parent_commits",{}).get("four_arm_r5")}`, BG-streak `{inv.get("published_parent_commits",{}).get("bg_streak5")}`, threshold sweep `{inv.get("published_parent_commits",{}).get("threshold_sweep")}`.','',
    f'- Reconstructed trajectories: {sum(1 for x in recon.get("episodes",[]) if x.get("status")=="complete")}/18 complete; step counts match in {sum(1 for x in recon.get("episodes",[]) if x.get("steps_match",x.get("steps")==x.get("recorded_steps")))}/18; initial settled RGB and simulator state exactly match the retained four-arm R5 captures for {sum(1 for x in recon.get("episodes",[]) if x.get("initial_rgb_exact_match_against_original_R5_capture",x.get("initial_rgb_exact_match_against_r5_capture")) and x.get("initial_sim_state_exact_match_against_original_R5_capture",x.get("initial_state_exact_match_against_r5_capture")))}/18. Source BG-streak records lack per-frame RGB/state checksums, so whole-sequence identity to the historical BG-streak run cannot be claimed. The initial CPU-only attempt failed because the LIBERO instance renderer requires EGL; the corrected replay ran with the existing EGL device and no OpenVLA policy inference.','',
    '- Data was replayed offline; no new policy-controlled simulator rollout, training, threshold tuning, or cache-policy change was performed.','',
    f'- Recorded-action deterministic self-replay: `{replay.get("status")}`; state hashes exact in {sum(bool(x.get("all_reconstructed_state_hashes_match")) for x in replay.get("episodes",[]))}/{len(replay.get("episodes",[]))}, full RGB hashes exact in {sum(bool(x.get("all_reconstructed_rgb_hashes_match")) for x in replay.get("episodes",[]))}/{len(replay.get("episodes",[]))}, terminal flags match in {sum(x.get("terminal_match") is True for x in replay.get("episodes",[]))}/{sum(x.get("terminal_match") is not None for x in replay.get("episodes",[]))} comparable episodes. RGB mismatches do not coincide with simulator-state mismatches in this self-replay; these are checks against reconstructed captures, not original BG-streak RGB hashes.','',
    '## Selected historical episode outcomes','',
    '| Threshold | Task/state | Success | Decisions | Mean actual reused visual tokens |','|---|---:|---:|---:|---:|']
for r in outcomes:body.append(f"| {r['threshold']} | {r['task']}/{r['state']} | {'success' if r['success'] else 'failure'} | {r['steps']} | {r['actual_reuse_mean']*100:.1f}% |")
body += ['', 'These are outcomes from the already completed threshold experiments, included to define the selected reversal/degradation/control cells. They are not the outcome of the diagnostic counterfactuals.','',
    '## A — Semantic query coverage and effective reuse exposure','',
    'The frozen task manifest extracts generic “bowl” for the black-bowl instructions. Task 4 omits the instruction-named cabinet and drawer; Task 5 omits the ramekin. Task 7 explicitly queries the stove. This is evidence of a lexical mapping gap, not proof those objects were semantically missed.','',
    '| Threshold | Role | Equal-cell mean of pooled role occupancy in actual reuse |','|---|---|---:|']
for tau in role_means:
    for role,val in role_means[tau].items():body.append(f'| {tau} | {role} | {val*100:.1f}% |' if val is not None else f'| {tau} | {role} | n/a |')
body += ['', 'The role statistic is the per-scenario ratio of fractional oracle role occupancy that landed in the actual logged K/V reuse set, averaged equally over the six selected cells. It is not semantic recall, object tracking, or evidence of causation. The reconstructed role masks report zero valid fractional mass for `task_relevant_fixtures` and `task_relevant_objects`; those roles are therefore not interpretable here. The row-level data and exposure by source age are in `effective_role_exposure.csv` and `transition_source_age_metrics.csv`.','',
    'The BG-streak JSON lacks semantic foreground token identities. Therefore historical semantic union miss counts, query-specific recall, FG→BG mask transitions, and the amount corrected by attention/streak cannot be reconstructed from the saved counts. On the selected frozen step-1 Task 4 frames, adding cabinet/drawer phrases expanded FG by 40–60 cells, 36–56 of which had been reused under the original query set. Across those added cells, 47–54 had zero occupancy in the available seven role masks; the role set does not label cabinet/drawer, so this cannot identify whether those predictions protect the omitted fixture or unrelated image content. In the selected Task 5 step-1 frame, adding `ramekin` changed no FG cell. `query_intervention_metrics.csv` gives all 16 score-map variants.','',
    '## B — Dense reference and bounded representation comparison','',
    f'- Bounded diagnostic matrix status: `{case_state.get("status")}`, {len(cases)}/{case_state.get("total",18)} cases. Each case is one predeclared adjacent observation pair: full Fresh source at step 0, recorded BG-streak freshness mask at step 1.','',
    '- The production selective projection and dense-project-then-substitute reference use the same current hidden states, mask, source rows, position indices, and backend. The row substitution/indexing logic is aligned, but BF16 projection results are not numerically identical when GEMM row counts differ; see `rolling_dense_equivalence_metrics.csv`. This validates the assembly path within the measured numerical tolerance, not historical cache correctness for all episodes.','',
    '- The first bounded case projected 254 K rows/layer and 254 V rows/layer while keeping Q at 292 rows/layer; the recorded visual partition was 218 refreshed and 38 reused. The maximum selective-vs-dense assembled-cache K/V difference was zero. A SHA-256 of source cache content was unchanged across the call.','',
    '- Selective and dense-project-then-substitute paths agree on action tokens in most cells, but BF16 K/V projections show shape-dependent numerical differences: reducing the projected row count changes GEMM shape/rounding. At thresholds 0.409/0.475/0.500, action tokens match between the two paths in 6/6, 6/6, and 5/6 cells; max per-layer K/V absolute differences reach 0.0/0.375/0.25 for K and 0.0/0.1797/0.1953 for V. This is not an exact numerical-equivalence result. The full-Fresh K/V reference yields exact Fresh logits by construction and does not isolate the causal contribution of stale versus context-dependent rows.','',
    'Per-layer token-weighted L2 errors are in `layerwise_kv_error_metrics.csv`. They use feature-tensor norms and should not be interpreted as a physical action error. Fresh recomputed rows become context-dependent after earlier layers; the one-step test establishes a mechanism-consistent discrepancy but not the historical magnitude of multi-generation source-context error. The full-Fresh cache reference is not evidence that current-Fresh substitution causally fixes selective reuse, because it reconstructs the Fresh cache path. `layerwise_hidden_state_metrics.csv`, B1/B3/B4, layer-restricted substitutions, and source-generation replay are not yet available.','',
    '## C — Attention distortion and limits','',
    'The bounded check computes layer-15 text-query-to-visual-key relevance from the same observation with (i) selective assembled Q/K and (ii) fully Fresh Q/K, using the Stage 3C query positions, RoPE, SDPA-compatible causal/padding mask, scaling and head/query aggregation. The first case had Pearson 0.9984, Spearman 0.9933, relative L2 4.96%, normalized JS 0.000668, with almost identical total visual attention mass (0.189736 vs 0.189632). The small JS and high rank correlation suggest modest score distortion in that one pair, but do not test whether top-10% selection changes on a subsequent decision.','',
    f"Four cross-Q/K score combinations are exported in `attention_qk_counterfactual_metrics.csv` for {len(set(x['scenario'] for x in cross_rows))} cells. The step-2 C0/C1/C2 and matched-random matrix has {len(intervention_rows)} condition rows across {len(set(r.get('scenario') for r in intervention_rows))} fixed observation cells; see `attention_intervention_metrics.csv`. These are single-decision frozen-observation tests, not sequential attention feedback. The evaluated conditions use identical final reuse counts per cell, so this matrix tests token choice at a fixed budget, not budget changes.",'',
    'Decoded translation, rotation and gripper discrepancies are reported in separate units/columns; they are not collapsed into a mixed-unit scalar. The following comparison is descriptive and equally weights scenario/threshold cells; random controls are averaged within their three seeded draws.','',
    '| Condition | Cells/draws | Exact action-token matches | Mean translation MAE | Mean rotation MAE | Mean gripper absolute difference |','|---|---:|---:|---:|---:|---:|']
def intervention_group(prefix):
    rr=[r for r in intervention_rows if r.get('condition','').startswith(prefix)]
    # First average randomized draws within cell; then average cells equally.
    grouped={}
    for r in rr:
        key=(r.get('scenario'),r.get('condition','').split('_seed_')[0])
        grouped.setdefault(key,[]).append(r)
    cellrows=[]
    for values in grouped.values():
        cellrows.append({k:statistics.mean(float(v[k]) for v in values if v.get(k) not in ('',None))
                         for k in ('translation_mae_vs_fresh','rotation_mae_vs_fresh','gripper_abs_delta_vs_fresh')})
    return rr,cellrows
for label,prefix in [('C0 previous assembled attention','C0_previous_assembled_attention'),
                     ('C1 previous Fresh attention','C1_previous_fresh_attention'),
                     ('C2 current Fresh attention (oracle lag removal)','C2_current_fresh_attention_oracle'),
                     ('C3 random, C0 budget','C3_matched_random_C0')]:
    rr,cells=intervention_group(prefix)
    if not rr:continue
    ncell=len(cells)
    exact=sum(bool(r.get('action_tokens_equal_fresh')) for r in rr)
    trans=[x['translation_mae_vs_fresh'] for x in cells if 'translation_mae_vs_fresh' in x]
    rot=[x['rotation_mae_vs_fresh'] for x in cells if 'rotation_mae_vs_fresh' in x]
    grip=[x['gripper_abs_delta_vs_fresh'] for x in cells if 'gripper_abs_delta_vs_fresh' in x]
    body.append(f"| {label} | {ncell} | {exact}/{len(rr)} draws/cells | {statistics.mean(trans):.6f} | {statistics.mean(rot):.6f} | {statistics.mean(grip):.6f} |" if trans and rot and grip else f'| {label} | {ncell} | n/a | n/a | n/a | n/a |')
body += ['',
    'The aggregate hides threshold-dependent reversals. The rows below compare the same six cells separately at each threshold; C3 averages three fixed seeds within each cell. Reuse budgets match within each cell, and the same seeded random masks are repeated under C0/C1/C2 labels when their added-token budgets coincide, so those labels are not independent random samples.','',
    '| Threshold | Condition | Cells/draws | Exact action-token agreement | Translation MAE | Rotation MAE | Gripper difference |','|---|---|---:|---:|---:|---:|---:|']
for tau in ('0.475','0.500'):
    for label,prefix in [('C0 assembled','C0_previous_assembled_attention'),('C1 previous Fresh','C1_previous_fresh_attention'),
                         ('C2 current Fresh','C2_current_fresh_attention_oracle'),('C3 matched random, C0 budget','C3_matched_random_C0')]:
        rr=[r for r in intervention_rows if r.get('condition','').startswith(prefix) and r.get('scenario','').endswith('tau'+tau)]
        grouped={}
        for r in rr:grouped.setdefault(r.get('scenario'),[]).append(r)
        cells=[]
        for group_rows in grouped.values():
            cells.append({k:statistics.mean(float(z[k]) for z in group_rows if z.get(k) not in ('',None))
                          for k in ('translation_mae_vs_fresh','rotation_mae_vs_fresh','gripper_abs_delta_vs_fresh')})
        if not rr or not cells:continue
        val=lambda k:statistics.mean(z[k] for z in cells)
        body.append(f"| {tau} | {label} | {len(cells)}/{len(rr)} | {sum(bool(z.get('action_tokens_equal_fresh')) for z in rr)}/{len(rr)} | {val('translation_mae_vs_fresh'):.6f} | {val('rotation_mae_vs_fresh'):.6f} | {val('gripper_abs_delta_vs_fresh'):.6f} |")
body += ['',
    '## Hypothesis evidence assessment','',
    '| Hypothesis | Current conclusion | Evidence | What would change the conclusion |','|---|---|---|---|',
    '| A: incomplete queries | Query-map sensitivity observed; role/action effect inconclusive | Added phrases change many predicted cells, but most have no available role-label occupancy; omitted fixture labels are absent. | Category-specific fixture masks and cloned-cache query/role refresh versus budget-matched random/high-attention action tests. |',
    '| B: contextual inconsistency | Mechanistic association observed; action-level cause inconclusive | Age-zero recomputed K/V error grows with depth after layer 0. First reuse source was Fresh, so measured old-row difference is temporal drift; multi-generation context error is unknown. | Layer-restricted substitutions, common-prefix logits, and multi-generation source tracing with matched controls. |',
    '| C: attention feedback | Distortion observed; harmful feedback not established | 18 fixed-frame score comparisons and 12 C0/C1/C2 fixed-budget action comparisons; C1 effects reverse between thresholds. | Exact protection-set overlap and sequential previous-Fresh attention replay, with matched random swaps. |','',
    '## Limitations and incomplete required stages','',
    f"This package is explicitly **not complete** against the requested definition of completion. Missing items and reasons are enumerated in `diagnostic_data_gaps.csv`. Remaining work includes common-observation sequential policy replay and teacher-forced common-prefix logits; query-conditioned action interventions; oracle-role refresh vs random/high-attention controls; source/current simulator instance-level feature drift; multi-generation source decomposition; B1/B3/B4 and layer-restricted interventions; exact attention mask overlap and sequential feedback; clustered uncertainty intervals; and the full requested figure suite.",'',
    'The source records support precise role exposure but not per-query maps or historical attention vectors. Reconstruction mitigates missing images/states, but the original BG-streak per-frame checksums are absent. Transformer/tokenizer versions in the validated container differ from the older pinned versions expected by model metadata (4.49.0/0.21.0 vs 4.40.1/0.19.1); no dependency was changed. All outcomes are exploratory and the six scenario cells are not a population sample.','',
    '## Reproduction and artifact index','',
    '- `artifact_inventory.json`, `reconstruction_validation_corrected.json`, `replay_determinism_validation.json`, `diagnostic_configuration.json`, `run_fingerprints.json`.','- `selected_scenario_outcomes.csv`, `effective_role_exposure.csv`, `scenario_role_exposure_summary.csv`, `transition_source_age_metrics.csv`.','- `rolling_dense_reference_validation.json`, `rolling_dense_equivalence_metrics.csv`, `layerwise_kv_error_metrics.csv`, `action_divergence_metrics.csv`, `attention_distortion_metrics.csv`, `attention_qk_counterfactual_metrics.csv`, `attention_intervention_metrics.csv`, `diagnostic_data_gaps.csv`.','- `query_intervention_metrics.csv` contains the frozen score-map query variants.','- `visual_gallery/README.md` contains six representative paired RGB/oracle-role/reuse overlays; `visual_gallery/gallery_manifest.csv` records their source hashes.','',
    'The 16 query variants were score-map-only. The 12 C0/C1/C2 cases and matched random draws were one-step, fixed-observation action diagnostics. No task actions were applied to LIBERO for these counterfactuals. Do not interpret this report as a final causal diagnosis.','']
body += ['', '### Multi-cell bounded comparison (scenario cells weighted equally)', '',
    '| Threshold | Fresh/reused tokens | Selective = dense-substitute action tokens | Selective = Fresh action tokens | Full-Fresh K/V reference = Fresh logits | Mean JS (selective vs Fresh logits) | Median attention rank ρ |','|---|---:|---:|---:|---:|---:|---:|']
for tau in ('0.409','0.475','0.500'):
    cc=[d for d in cases if d.get('threshold')==tau]
    if not cc:continue
    mean_js=[d.get('selective_vs_fresh_logit_distribution',{}).get('jensen_shannon_mean') for d in cc]
    mean_js=[float(x) for x in mean_js if x is not None]
    rank=[d.get('fresh_attention_vs_assembled_attention',{}).get('spearman') for d in cc]
    rank=[float(x) for x in rank if x is not None]
    body.append(f"| {tau} | {statistics.mean(d['reused_token_count'] for d in cc):.1f} / {statistics.mean(d['fresh_token_count'] for d in cc):.1f} | {sum(d.get('action_token_ids_equal') is True for d in cc)}/{len(cc)} | {sum(d.get('selective_vs_fresh_action_tokens_equal') is True for d in cc)}/{len(cc)} | {sum(d.get('b2_vs_fresh_max_logit_abs_delta')==0 for d in cc)}/{len(cc)} | {statistics.mean(mean_js):.5f} | {statistics.median(rank):.4f} |" if mean_js and rank else f'| {tau} | n/a | {len(cc)} cases | n/a | n/a | n/a | n/a |')
body += ['', '### Layerwise K/V errors (mean over available scenario cells; tensor L2 is descriptive)', '',
    '| Threshold | Layer | Tensor | Group | Context error L2 | Temporal drift L2 | Mean cosine distance |','|---|---:|---|---|---:|---:|---:|']
for tau in ('0.409','0.475','0.500'):
    for layer in (0,1,7,15,23,31):
        for kind in ('k','v'):
            for group in ('recomputed','reused'):
                rr=[x for x in layer_rows if x['scenario'].endswith('tau'+tau) and int(x['layer'])==layer and x['tensor']==kind and x['group']==group]
                if not rr:continue
                vals={k:statistics.mean(float(x[k]) for x in rr) for k in ('context_error_l2','temporal_drift_l2','mean_cosine_distance')}
                body.append(f"| {tau} | {layer} | {kind.upper()} | {group} | {vals['context_error_l2']:.4f} | {vals['temporal_drift_l2']:.4f} | {vals['mean_cosine_distance']:.6f} |")
if query_rows:
    body += ['', '### Frozen score-map query variants', '',
        '| Task/state | Variant | Added FG tokens | Added tokens in baseline reuse | Extra-role occupancy (patch equivalents) | Added zero-role tokens |','|---|---|---:|---:|---|---:|']
    for r in query_rows:
        body.append(f"| {r['task_id']}/{r['state_id']} | {r['variant']} | {r['additional_protected_tokens']} | {r['additional_tokens_that_were_reused']} | `{r['extra_role_occupancy_patch_equiv']}` | {r['added_tokens_with_zero_saved_role_occupancy']} |")
(OUT/'DIAGNOSTIC_REPORT.md').write_text('\n'.join(body))
(OUT/'README.md').write_text('# Mechanistic failure diagnosis — current evidence\n\n'+status+'\n\nSee [DIAGNOSTIC_REPORT.md](DIAGNOSTIC_REPORT.md) for methods, measured results, provenance and required follow-up. The actual status is in [RUN_STATUS.json](RUN_STATUS.json).\n\nVisual examples: [gallery README](visual_gallery/README.md).\n')
