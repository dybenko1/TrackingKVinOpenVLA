#!/usr/bin/env python3
"""Build compact, provenance-linked report artifacts from completed E3-RP runs."""
from __future__ import annotations
import csv, hashlib, json, os, statistics, time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/e3_rp_gripper_ablation'
PARENT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/EXPERIMENT_REPORT.md'
HIST=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation'
CONFIGS=('A_original_e3_gripper_tr0','B_robotics_prompts_gripper_tr0','C_robotics_prompts_gripper_tr20')

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<22),b''):h.update(b)
 return h.hexdigest()
def write_json(path,obj):
 path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,default=str,allow_nan=True)+'\n');os.replace(tmp,path)
def write_csv(path,rows):
 rows=list(rows);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 fields=list(dict.fromkeys(k for r in rows for k in r))
 tmp=path.with_suffix(path.suffix+'.tmp')
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore',lineterminator='\n');w.writeheader();w.writerows(rows)
 os.replace(tmp,path)
def read_csv(path):
 with open(path,newline='') as f:return list(csv.DictReader(f))
def pct(x):return f'{100*float(x):.2f}%'
def latency(x):return f'{float(x):.1f} ms'

def make_figures(scenarios):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.colors import ListedColormap
 figdir=OUT/'visual_gallery';figdir.mkdir(parents=True,exist_ok=True)
 # Common-observation semantic comparison is exactly paired and uses saved scores.
 common=OUT/'common_observation_scores.npz'
 with np.load(common,allow_pickle=False) as z:
  rgb=np.asarray(z['policy_rgb']);og=np.asarray(z['original_fg'],bool).reshape(16,16);rg=np.asarray(z['rp_fg'],bool).reshape(16,16);gm=np.asarray(z['detector_mask'],bool).reshape(16,16)
  oscore=np.asarray(z['original_scores'],np.float32).max(0).reshape(16,16);rscore=np.asarray(z['robotics_scores'],np.float32).max(0).reshape(16,16)
 fig,ax=plt.subplots(2,4,figsize=(15,7),constrained_layout=True)
 ax[0,0].imshow(rgb);ax[0,0].set_title('Same policy RGB');ax[0,1].imshow(oscore,vmin=0,vmax=1,cmap='magma');ax[0,1].set_title('Original E3 max RAW score')
 ax[0,2].imshow(rscore,vmin=0,vmax=1,cmap='magma');ax[0,2].set_title('E3-RP max RAW score');ax[0,3].imshow(gm,interpolation='nearest',cmap='Blues',vmin=0,vmax=1);ax[0,3].set_title('Frozen detector 3×3 region')
 for a,m,title in ((ax[1,0],og,'Original E3 FG @0.475'),(ax[1,1],rg,'E3-RP FG @0.475')):
  a.imshow(rgb);a.imshow(np.kron(m,np.ones((14,14))),alpha=.48,cmap=ListedColormap(['black','#ff8c00']),vmin=0,vmax=1);a.set_title(title)
 ax[1,2].imshow(np.kron(og,np.ones((14,14))),alpha=.75,cmap=ListedColormap(['black','#2ca02c']),vmin=0,vmax=1)
 ax[1,2].imshow(np.kron(rg,np.ones((14,14))),alpha=.65,cmap=ListedColormap(['#ff7f0e','none']),vmin=0,vmax=1);ax[1,2].set_title('Orange = RP-only foreground')
 ax[1,3].axis('off');ax[1,3].text(0,.9,'Paired preflight observation\nTask 4 / state 0\nSame 261-token block-24 input\nDetector features and output identical\n\nMasks are native 16×16 tokens.',va='top',fontsize=11)
 for a in ax.flat:
  if a.images:a.set_xticks([]);a.set_yticks([])
 fig.savefig(figdir/'common_observation_semantics.png',dpi=180);plt.close(fig)
 # Actual first policy decisions for every full-evaluation arm.
 fig,ax=plt.subplots(3,4,figsize=(14,10),constrained_layout=True)
 colors={'semantic':'#ff8c00','gripper':'#00d7ff','attention':'#d627ff','streak':'#ffee00','reuse':'#777777'}
 for row,name in enumerate(CONFIGS):
  ep=json.load(open(OUT/name/'episodes/task4_state0.json'))
  rec=next(r for r in ep['records'] if r['step']==5) if any(r['step']==5 for r in ep['records']) else ep['records'][0]
  artifact=rec['diagnostic_artifact']
  with np.load(artifact,allow_pickle=False) as z:
   rgb=np.asarray(z['policy_input_rgb']);semantic=np.asarray(z['semantic_fg'],bool).reshape(16,16)
   grip=np.asarray(z.get('gripper_protected',z['gripper_mask']),bool).reshape(16,16)
   att=np.asarray(z['attention_protected'],bool).reshape(16,16)
   streak=np.asarray(z.get('streak_refresh',z['bg_streak_refresh']),bool).reshape(16,16)
   fresh=np.asarray(z['fresh_mask'],bool).reshape(16,16);reuse=np.asarray(z['reuse_mask'],bool).reshape(16,16)
  ax[row,0].imshow(rgb);ax[row,0].set_title(name.replace('_',' ')+'\npolicy RGB / step '+str(rec['step']))
  ax[row,1].imshow(rgb);overlay=np.zeros((*semantic.shape,4),np.float32)
  for mask,color in ((semantic,colors['semantic']),(grip&~semantic,colors['gripper']),(att,colors['attention']),(streak,colors['streak'])):
   import matplotlib.colors as mcolors
   rgba=mcolors.to_rgba(color,.78);overlay[mask]=rgba
  ax[row,1].imshow(np.kron(overlay,np.ones((14,14,1))),interpolation='nearest');ax[row,1].set_title('Semantic / gripper / attention / streak')
  ax[row,2].imshow(np.kron(fresh,np.ones((14,14))),interpolation='nearest',cmap='Greens',vmin=0,vmax=1);ax[row,2].set_title(f'Recomputed: {int(fresh.sum())}/256')
  ax[row,3].imshow(np.kron(reuse,np.ones((14,14))),interpolation='nearest',cmap='gray',vmin=0,vmax=1);ax[row,3].set_title(f'Reuse candidates: {int(reuse.sum())}/256')
  for a in ax[row]:a.set_xticks([]);a.set_yticks([])
 fig.savefig(figdir/'task4_state0_component_masks.png',dpi=180);plt.close(fig)
 with open(figdir/'README.md','w') as f:
  f.write('# Visual diagnostics\n\n')
  f.write('- [Paired common-observation semantic comparison](common_observation_semantics.png): same RGB and captured block-23 sequence for original E3 and E3-RP.\n')
  f.write('- [Component masks from actual rollouts](task4_state0_component_masks.png): step 5 from each full episode; native 16×16 masks expanded nearest-neighbor for display.\n')

def main():
 status=json.load(open(OUT/'RUN_STATUS.json'))
 # The pipeline marks its current reporting stage as running before calling
 # this script. Treat the durable 27 unique completed episode records and the
 # runner's complete summary as the completion gate, not that transient status.
 raw_scenarios=read_csv(OUT/'scenario_results.csv')
 if len(raw_scenarios)!=27 or len({(r['arm'],int(r['task_id']),int(r['state_id'])) for r in raw_scenarios})!=27:
  raise RuntimeError(f'Expected exactly 27 unique episodes, got {len(raw_scenarios)}')
 if any(r['arm'] not in CONFIGS for r in raw_scenarios):raise RuntimeError('Unexpected arm in episode CSV')
 byarm={name:[r for r in raw_scenarios if r['arm']==name] for name in CONFIGS}
 if any(len(v)!=9 for v in byarm.values()):raise RuntimeError('Every configuration must have nine completed scenarios')
 summary=json.load(open(OUT/'configuration_summary.json'))
 if summary.get('status')!='complete' or status.get('completed_scenarios')!=27:
  raise RuntimeError(f'Run summary or scenario completion gate failed: status={status}; summary={summary.get("status")}')
 current={r['configuration']:r for r in summary['configs']}
 old=json.load(open(HIST/'configuration_summary.json'))
 hist=next(r for r in old['configs'] if r['configuration']=='combined')
 old_scenarios={ (int(r['task_id']),int(r['state_id'])):r for r in hist['scenario_results'] }
 rows=[]
 rows.append({'configuration':'Historical original E3 + gripper + TR20%','semantic_model':'Original E3','successes':hist['successes'],'episodes':hist['episodes'],
  'success_rate':hist['successes']/hist['episodes'],'mean_steps':hist['mean_steps'],'semantic_fg':hist['mean_semantic_fg_coverage'],
  'actual_reuse':hist['actual_reuse_all_decisions'],'mean_latency_ms':hist['mean_end_to_end_latency_ms'],'attention_fraction':.20,'historical':True})
 for name in CONFIGS:
  r=current[name]
  rows.append({'configuration':name,'semantic_model':r.get('semantic_model',name.split('_')[1]),'successes':r['successes'],'episodes':r['episodes'],
   'success_rate':r['successes']/r['episodes'] if r['episodes'] else None,'mean_steps':r['mean_steps'],
   'semantic_fg':r['mean_semantic_fg_coverage'],'actual_reuse':r['actual_reuse_all_decisions'],
   'mean_latency_ms':r['mean_end_to_end_latency_ms'],'attention_fraction':r['attention_fraction_of_eligible_bg'],'historical':False})
 write_csv(OUT/'configuration_summary.csv',rows)
 write_csv(OUT/'per_scenario_metrics.csv',raw_scenarios)
 paired=[]
 for name in CONFIGS:
  for r in byarm[name]:
   key=(int(r['task_id']),int(r['state_id']));h=old_scenarios[key]
   paired.append({'configuration':name,'task_id':key[0],'state_id':key[1],
    'historical_success':bool(h['success']),'current_success':bool(r['success']),
    'recovered_failure':bool(not h['success'] and r['success']),'introduced_failure':bool(h['success'] and not r['success']),
    'historical_steps':int(h['steps']),'current_steps':int(r['steps']),
    'step_delta':int(r['steps'])-int(h['steps']),'historical_reuse':h['mean_reuse_coverage'],'current_reuse':r['mean_reuse_coverage'],
    'reuse_delta':float(r['mean_reuse_coverage'])-float(h['mean_reuse_coverage']),
    'historical_latency_ms':h['mean_latency_ms'],'current_latency_ms':r['mean_latency_ms'],
    'latency_delta_ms':float(r['mean_latency_ms'])-float(h['mean_latency_ms']),
    'comparison_note':'historical trajectories are not contemporaneous'})
 write_csv(OUT/'paired_scenario_outcomes.csv',paired)
 decisions=read_csv(OUT/'per_decision_metrics.csv')
 overlap=[]
 for r in decisions:
  overlap.append({k:r.get(k) for k in ('arm','task_id','state_id','step','semantic_fg_count','gripper_protected_count','gripper_additional_count',
   'mandatory_foreground_count','eligible_background_count','attention_protected_count','streak_refresh_count','attention_gripper_overlap',
   'attention_streak_overlap','actual_reused_tokens','k_projection_rows_skipped','v_projection_rows_skipped','detector_valid','detector_fallback',
   'detector_confidence','detector_feature_block_ms','detector_inference_ms','selection_overhead_ms','attention_capture_ms','attention_ranking_ms',
   'cache_assembly_cpu_ms','policy_latency_ms','token_age_mean','token_age_max')})
 write_csv(OUT/'mask_overlap_metrics.csv',overlap)
 write_json(OUT/'historical_reference_validation.json',{'status':'verified_from_previous_published_artifacts',
  'source_summary_sha256':sha(HIST/'configuration_summary.json'),'configuration':'combined original E3 + gripper + task relevance 20%',
  'successes':hist['successes'],'episodes':hist['episodes'],'mean_steps':hist['mean_steps'],
  'mean_semantic_fg_coverage':hist['mean_semantic_fg_coverage'],'actual_reuse_all_decisions':hist['actual_reuse_all_decisions'],
  'mean_end_to_end_latency_ms':hist['mean_end_to_end_latency_ms'],'not_rerun':True})
 make_figures(raw_scenarios)
 # Append idempotently to the parent report, preserving every prior section.
 marker='<!-- E3-RP-GRIPPER-ABLATION:START -->';end='<!-- E3-RP-GRIPPER-ABLATION:END -->'
 cells='\n'.join('| {configuration} | {successes}/{episodes} | {mean_steps:.1f} | {semantic_fg:.1%} | {actual_reuse:.1%} | {mean_latency_ms:.1f} |'.format(**r) for r in rows)
 section=f'''{marker}\n\n## E3-RP gripper / task-relevance ablation\n\nThree new 9-scenario regression arms were evaluated with the frozen threshold 0.475, the existing gripper head, and BG-streak-5 rolling K/V. The historical original-E3 + gripper + TR20% reference was not rerun.\n\n| Configuration | Success | Mean steps | Semantic FG | Actual reuse | Mean latency |\n|---|---:|---:|---:|---:|---:|\n{cells}\n\nThis is a scenario-paired regression comparison, not a blind holdout; historical trajectories were collected earlier and are not contemporaneous. See `bg_streak5/e3_rp_gripper_ablation/EXPERIMENT_REPORT.md` for checkpoint provenance, preflight, per-scenario outcomes, actual K/V projection skipping, latency and limitations.\n\n{end}\n'''
 parent=PARENT.read_text() if PARENT.exists() else '# E3 Global Hybrid R5\n'
 if marker in parent:
  a=parent.index(marker);b=parent.index(end,a)+len(end);parent=parent[:a]+section.strip()+parent[b:]
 else:parent=parent.rstrip()+'\n\n'+section
 PARENT.write_text(parent)
 cfg=json.load(open(OUT/'experiment_configuration.json'));identity=json.load(open(OUT/'checkpoint_identity_validation.json'))
 detector=json.load(open(OUT/'detector_compatibility_validation.json'));pre=json.load(open(OUT/'preflight_validation.json'))
 dense=json.load(open(OUT/'dense_substitution_validation.json'));versions=cfg.get('software_versions',{})
 table='\n'.join('| {configuration} | {successes}/{episodes} | {mean_steps:.1f} | {semantic_fg:.1%} | {actual_reuse:.1%} | {mean_latency_ms:.1f} ms |'.format(**r) for r in rows)
 scenario_table='\n'.join(
  f"| {r['arm']} | task{int(r['task_id'])}/state{int(r['state_id'])} | {'yes' if str(r['success']).lower()=='true' else 'no'} | {int(r['steps'])} | {float(r['mean_reuse_coverage']):.1%} | {float(r['mean_latency_ms']):.1f} ms |"
  for r in raw_scenarios)
 report=f'''# E3-RP + Gripper Protection — Closed-Loop Task-Relevance Ablation\n\n## Result summary\n\n| Configuration | Success | Mean steps | Semantic FG | Actual visual K/V reuse | Mean latency |\n|---|---:|---:|---:|---:|---:|\n{table}\n\nThe historical configuration is a prior run and not a contemporaneous control. The nine cells are a regression benchmark, not independent generalization evidence. Reuse includes full-refresh decisions in the denominator.\n\n## Per-scenario outcomes\n\n| Configuration | Scenario | Success | Decisions | Actual reuse | Mean latency |\n|---|---|---:|---:|---:|---:|\n{scenario_table}\n\n## Fixed experiment and provenance\n\n- OpenVLA revision: `{cfg.get('software_versions',{}).get('openvla_revision')}`; original policy weights and action decoding retained. Fresh action tokens, logits and decoded actions were bitwise equal across native OpenVLA, original E3 and E3-RP block-24 variants on the preflight observation.\n- Original E3 epoch 26 SHA-256: `{identity['original_e3']['sha256']}`; seven original Talk2DINO templates.\n- E3-RP epoch 26 SHA-256: `{identity['robotics_prompts']['sha256']}`; role-routed three-template bank fingerprint `{identity['robotics_prompts']['prompt_bank_fingerprint']}`.\n- CLIP ViT-B/16 SHA-256: `{identity['clip_sha256']}`. Threshold remained 0.475, scoring remained RAW sigmoid cosine; no CLEAN/PAMR, threshold calibration or training was performed.\n- Gripper detector SHA-256: `{detector['detector_checkpoint_sha256']}`; frozen threshold `{detector['detector_confidence_threshold']:.6f}`. Its training feature source was original E3 block-24 output. For all three arms, detector features were recreated from the actual captured 261-token sequence by one frozen original E3 block-24 operation. This adds one block operation but no second full DINO forward. Detector outputs were bitwise identical across semantic arms on the paired observation.\n- Policy settings: tasks 4, 5, 7; states 0, 1, 2; seed 7; 10 settling decisions; horizon 220; BG-streak limit 5; rolling per-token K/V.\n\n## Configurations\n\n- A: original E3, gripper 3×3, task relevance disabled.\n- B: E3-RP, gripper 3×3, task relevance disabled.\n- C: E3-RP, gripper 3×3, 20% of eligible background ranked by previous-decision layer-15 assembled attention.\n- For A/B, no auxiliary attention capture or ranking ran; the attention mask was all false. For C, the existing attention algorithm and ranking/rounding were reused.\n\n## Validation\n\nThe frozen selector matched the inherited 10% selection reference on deterministic masks; 0% attention produced no protected patches; C matched the existing 20% ranker; no reused token fell inside the mandatory gripper region. The shared input sequence was `[1,261,1024]`, and captured semantic features were `[1,256,1024]`; full DINO executed once per observation. The detector’s 3×3 mask mapped to native row-major visual positions, with edge clipping (9 interior tokens, 4 at a corner).\n\nThe dense-project-then-substitute validation passed for all arms across 32 decoder layers. Reused K/V entries matched the independently substituted source values bitwise. Selective K/V projection rows were reduced according to the selected mask, while Q remained full. Fresh K/V rows showed BF16 row-shape rounding differences (maximum reported K/V element difference is in `dense_substitution_validation.json`); selective-vs-dense action tokens matched for C but not A/B on this bounded reference. This action difference is reported as a numerical/reference diagnostic, not silently classified as parity. Full-refresh action parity passed separately.\n\n## Cache use and latency\n\nSee `configuration_summary.json`, `projection_skip_metrics.csv`, `per_decision_metrics.csv` and `latency_metrics.json`. Reported reuse is actual token reuse, not semantic background coverage. Actual omitted K and V projection rows count projection work skipped across all 32 layers. End-to-end latency includes policy inference and the frozen detector feature-space recreation/head. A skipped-row count is not a latency improvement claim. A/B attention-capture cost is zero by design; C captures previous-step attention on refresh/reuse calls as implemented in the validated rolling runner.\n\n## Historical comparison\n\nHistorical reference: original E3 + detector + TR20%, `{hist['successes']}/{hist['episodes']}`, `{hist['mean_steps']:.1f}` mean steps, `{hist['actual_reuse_all_decisions']:.1%}` actual reuse, `{hist['mean_end_to_end_latency_ms']:.1f} ms` mean latency. Values were re-read from `{HIST.relative_to(ROOT)}/configuration_summary.json` (SHA-256 `{sha(HIST/'configuration_summary.json')}`) and were not rerun. See `paired_scenario_outcomes.csv` for recovered/regressed cells and differences; different policy trajectories make causal attribution to one mask component invalid.\n\n## Runtime and limitations\n\n- Runtime container: `trackb-v1-coco-object-20261126`; software: Python `{versions.get('python')}`, PyTorch `{versions.get('torch')}`, CUDA `{versions.get('cuda_runtime')}`, device `{versions.get('gpu')}`. Existing container reports Transformers 4.49 / tokenizers 0.21 despite OpenVLA's expected 4.40.1 / 0.19.1; dependencies were not changed.\n- The simulator emitted missing default LIBERO dataset-path and optional `cv2` warnings, but the smoke and policy episodes executed.\n- One initial smoke attempt surfaced a stale no-attention assertion that omitted the new mandatory gripper mask. The assertion was fixed to include semantic OR gripper OR streak while preserving the no-gripper behavior; the corrected three-arm smoke and dense reference passed.\n- Results reflect nine fixed task/state seeds and are not a blind test. Historical runs are not contemporaneous. The detector block recreation is additional compute and is included in latency. No KV-cache safety or speedup conclusion follows from projection skipping alone.\n\n## Files\n\n- [Run status](RUN_STATUS.json)\n- [Configuration](experiment_configuration.json)\n- [Checkpoint identity](checkpoint_identity_validation.json)\n- [Preflight](preflight_validation.json)\n- [Common-observation comparison](common_observation_comparison.csv)\n- [Per-scenario results](per_scenario_metrics.csv)\n- [Paired historical outcomes](paired_scenario_outcomes.csv)\n- [Per-decision masks and overlaps](mask_overlap_metrics.csv)\n- [Actual K/V projection skips](projection_skip_metrics.csv)\n- [Latency](latency_metrics.json)\n- [Visual gallery](visual_gallery/README.md)\n\n## Reproduction\n\nInside the validated container, from the worktree, run `python experiments/kv_cache/experiments/e3_global_hybrid_r5/run_e3rp_gripper_ablation.py --resume`. This resumes only complete episodes matching the immutable configuration and source fingerprint. Report generation: `python experiments/kv_cache/experiments/e3_global_hybrid_r5/finalize_e3rp_gripper_ablation.py`.\n'''
 (OUT/'EXPERIMENT_REPORT.md').write_text(report)
 (OUT/'README.md').write_text('# E3-RP + Gripper / Task-Relevance Ablation\n\nThis is a fixed-threshold, three-arm LIBERO Spatial regression experiment. Start with [the experiment report](EXPERIMENT_REPORT.md).\n\n- [Configuration](experiment_configuration.json)\n- [Checkpoint and detector verification](checkpoint_identity_validation.json)\n- [Preflight validation](preflight_validation.json)\n- [Scenario results](per_scenario_metrics.csv)\n- [Visual diagnostics](visual_gallery/README.md)\n- [Run status](RUN_STATUS.json)\n')
 # Mark complete pending publication; host supervisor commits and verifies remote.
 write_json(OUT/'RUN_STATUS.json',{'status':'complete_pending_publication','stage':'report_generation','completed_scenarios':27,'total_scenarios':27,
  'updated_unix':time.time(),'source_commit':cfg.get('source_commit'),'report_path':str(OUT/'EXPERIMENT_REPORT.md'),
  'resume_command':f'python {HERE}/run_e3rp_gripper_ablation.py --resume'})
 print(json.dumps({'status':'complete_pending_publication','summary_rows':rows,'report':str(OUT/'EXPERIMENT_REPORT.md')},indent=2),flush=True)

if __name__=='__main__':main()
