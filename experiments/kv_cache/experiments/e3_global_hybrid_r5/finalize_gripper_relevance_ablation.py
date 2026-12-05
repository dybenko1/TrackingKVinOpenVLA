#!/usr/bin/env python3
"""Create compact tables and visual diagnostics from completed ablation episodes."""
from __future__ import annotations
import csv, json, math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[3]
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation'
ARMS=('baseline','gripper','relevance20','combined')
ROLES=('manipulated_objects','destination_objects','task_relevant_fixtures','task_relevant_objects','robot_arm','robot_gripper','robot_mount')

def read_json(p): return json.loads(Path(p).read_text())
def write_json(p,x):
 p=Path(p); t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,sort_keys=True,default=str)+'\n');t.replace(p)
def write_csv(p,rows):
 rows=list(rows);p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
def load_records():
 rows=[]
 for arm in ARMS:
  for p in sorted((OUT/arm/'episodes').glob('task*_state*.json')):
   e=read_json(p)
   if e.get('status')=='complete': rows.append((arm,e))
 return rows
def image_tile(rgb,mask=None,caption=''):
 im=Image.fromarray(np.asarray(rgb,dtype=np.uint8).copy()).resize((336,336),Image.Resampling.NEAREST)
 if mask is not None:
  m=np.asarray(mask,bool).reshape(16,16).repeat(14,0).repeat(14,1)
  overlay=np.asarray(im).copy(); col=np.zeros_like(overlay);col[:]=[34,220,95]
  overlay[m]=(0.45*overlay[m]+0.55*col[m]).astype(np.uint8);im=Image.fromarray(overlay)
 return im,caption
def make_gallery(records):
 gallery=OUT/'visual_gallery';gallery.mkdir(parents=True,exist_ok=True);manifest=[]
 # Paired step-zero views use the same initial observation across all arms.
 scenarios=sorted({(int(e['task_id']),int(e['state_id'])) for _,e in records})
 by={(arm,int(e['task_id']),int(e['state_id'])):e for arm,e in records}
 for tid,sid in scenarios:
  eps=[by.get((a,tid,sid)) for a in ARMS]
  if not all(eps):continue
  step_imgs=[]
  for arm,e in zip(ARMS,eps):
   rec=e['records'][0];p=Path(rec['diagnostic_artifact'])
   with np.load(p,allow_pickle=False) as z:
    rgb=np.asarray(z['policy_input_rgb']); sem=np.asarray(z['semantic_fg'],bool)
    grip=np.asarray(z['gripper_mask'],bool);att=np.asarray(z['attention_protected'],bool)
    streak=np.asarray(z['streak_refresh'],bool);reuse=np.asarray(z['reuse_mask'],bool)
    fresh=np.asarray(z['fresh_mask'],bool)
   step_imgs.append((arm,rgb,sem,grip,att,streak,fresh,reuse,rec))
  W,H=336,380;canvas=Image.new('RGB',(W*4,H*2),(250,250,250));draw=ImageDraw.Draw(canvas)
  labels=('RGB (policy input)','Semantic FG','Gripper protection','Attention protection','BG streak refresh','Final refresh','Reuse candidates')
  for i,(arm,rgb,sem,grip,att,streak,fresh,reuse,rec) in enumerate(step_imgs):
   masks=(None,sem,grip,att,streak,fresh,reuse)
   x=(i%4)*W;y=(i//4)*H
   draw.text((x+4,y+3),f'{arm} | task {tid}, state {sid} | success={eps[i]["success"]}',fill='black')
   for j,(mask,label) in enumerate(zip(masks,labels)):
    rr=j//4;cc=j%4;tx=x+cc*84;ty=y+22+rr*178
    # 84px thumbnails with readable per-mechanism label.
    thumb=Image.fromarray(rgb).resize((80,80),Image.Resampling.NEAREST)
    if mask is not None:
     m=np.asarray(mask,bool).reshape(16,16).repeat(5,0).repeat(5,1)[:80,:80]
     arr=np.asarray(thumb).copy(); color=np.zeros_like(arr);color[:]=[20,210,70]
     arr[m]=(0.4*arr[m]+0.6*color[m]).astype(np.uint8);thumb=Image.fromarray(arr)
    # Mark the detector's actual soft-argmax point on policy RGB for
    # detector-enabled arms; this is in the same 224px token coordinate frame.
    if j==0 and rec.get('detector_valid') and rec.get('detector_center_policy_xy'):
     px,py=rec['detector_center_policy_xy']
     if np.isfinite([px,py]).all():
      d0=ImageDraw.Draw(thumb);cx=int(round(float(px)*80/224));cy=int(round(float(py)*80/224))
      d0.ellipse((cx-4,cy-4,cx+4,cy+4),outline=(255,40,30),width=2)
      d0.line((cx-6,cy,cx+6,cy),fill=(255,255,255),width=1);d0.line((cx,cy-6,cx,cy+6),fill=(255,255,255),width=1)
    canvas.paste(thumb,(tx,ty+15));draw.text((tx,ty+2),label,fill='black')
   # Rows are compact grids for GitHub inspection; retain exact image files.
  path=gallery/f'task{tid}_state{sid}_step0000.png';canvas.save(path)
  manifest.append({'path':str(path.relative_to(OUT)),'task_id':tid,'state_id':sid,'step':0,'arms':list(ARMS),'selection':'paired same scenario initial observation'})
 # Detector held-out overlays are already produced from actual paired states.
 write_json(gallery/'gallery_manifest.json',manifest)
 idx=['# Visual gallery','', 'All panels use policy-input RGB and saved native 16×16 masks. Green overlay denotes selected/protected tokens. The four arm panels are aligned on the same scenario initial observation.', '']
 for r in manifest: idx += [f'### Task {r["task_id"]}, state {r["state_id"]}',f'![Task {r["task_id"]} state {r["state_id"]}]({Path(r["path"]).name})','']
 (gallery/'README.md').write_text('\n'.join(idx))
def main():
 records=load_records()
 if len(records)!=36: raise SystemExit(f'Need all 36 complete episodes, found {len(records)}')
 scenario=[];decision=[];role_rows=[];skip=[];age_rows=[]
 for arm,e in records:
  rr=e.get('records',[])
  if not rr:raise SystemExit('An episode contains no policy decisions')
  scenario.append({'arm':arm,'task_id':e['task_id'],'state_id':e['state_id'],'success':bool(e['success']),'steps':e['steps'],'termination':e.get('termination'),
   'mean_actual_reuse':float(np.mean([r['actual_reuse_coverage'] for r in rr])),'mean_latency_ms':float(np.mean([r['policy_latency_ms'] for r in rr])),
   'total_policy_inference_seconds':float(sum(r['policy_latency_ms'] for r in rr)/1000.)})
  for r in rr:
   decision.append({'arm':arm,**r})
   for name,val in (r.get('role_metrics') or {}).items():role_rows.append({'arm':arm,'task_id':e['task_id'],'state_id':e['state_id'],'step':r['step'],'role':name,**val})
   skip.append({'arm':arm,'task_id':e['task_id'],'state_id':e['state_id'],'step':r['step'],'fresh_tokens':r['refresh_count'],'reused_tokens':r['actual_reused_tokens'],
    'k_rows_skipped':r['k_projection_rows_skipped'],'v_rows_skipped':r['v_projection_rows_skipped'],'fallback':r.get('detector_fallback',False)})
   art=r.get('diagnostic_artifact')
   if art:
    with np.load(art,allow_pickle=False) as z:
     ages=np.asarray(z['token_age'],np.int16) if 'token_age' in z.files else np.maximum(int(r['step'])-np.asarray(z['source_steps'],np.int32),0)
    vals,counts=np.unique(ages,return_counts=True)
    age_rows.extend({'arm':arm,'task_id':e['task_id'],'state_id':e['state_id'],'step':r['step'],'source_age':int(a),'token_count':int(c)} for a,c in zip(vals,counts))
 summaries=[]
 for arm in ARMS:
  sr=[r for r in scenario if r['arm']==arm];dr=[r for r in decision if r['arm']==arm]
  if len(sr)!=9:raise SystemExit(f'{arm}: expected 9 episodes, found {len(sr)}')
  sel=[r for r in dr if int(r['step'])>0]
  gripper_role=[r.get('role_metrics',{}).get('robot_gripper',{}) for r in dr]
  manipulated_role=[r.get('role_metrics',{}).get('manipulated_objects',{}) for r in dr]
  summaries.append({'configuration':arm,'success':'%d/9'%(sum(r['success'] for r in sr)),'successes':sum(r['success'] for r in sr),'mean_steps':float(np.mean([r['steps'] for r in sr])),
   'mean_semantic_fg_pct':100*float(np.mean([r['semantic_fg_count']/256 for r in dr])),
   'mean_mandatory_fg_pct':100*float(np.mean([r['mandatory_foreground_count']/256 for r in dr])),
   'mean_actual_reuse_all_decisions_pct':100*float(np.mean([r['actual_reused_tokens']/256 for r in dr])),
   'mean_actual_reuse_selective_pct':100*float(np.mean([r['actual_reused_tokens']/256 for r in sel])) if sel else 0,
   'mean_skipped_k_rows_per_decision':float(np.mean([r['k_projection_rows_skipped'] for r in dr])),
   'mean_skipped_v_rows_per_decision':float(np.mean([r['v_projection_rows_skipped'] for r in dr])),
   'mean_gripper_new_patches':float(np.mean([r.get('gripper_additional_count',0) for r in dr])),
   'mean_attention_patches':float(np.mean([r.get('attention_protected_count',0) for r in dr])),
   'detector_failures':int(sum(not bool(r.get('detector_valid',False)) for r in dr)) if arm in ('gripper','combined') else None,
   'detector_fallback_decisions':int(sum(bool(r.get('detector_fallback',False)) for r in dr)) if arm in ('gripper','combined') else None,
   'mean_visible_gripper_area_inside_3x3':float(np.mean([x['gripper_region_coverage'] for x in gripper_role if x.get('valid')])) if arm in ('gripper','combined') and any(x.get('valid') for x in gripper_role) else None,
   'mean_manipulated_object_area_inside_gripper_3x3':float(np.mean([x['gripper_region_coverage'] for x in manipulated_role if x.get('valid')])) if arm in ('gripper','combined') and any(x.get('valid') for x in manipulated_role) else None,
   'mean_gripper_visible_area_exposed_to_reuse':float(np.mean([x['reused_fraction'] for x in gripper_role if x.get('valid')])) if any(x.get('valid') for x in gripper_role) else None,
   'mean_manipulated_object_area_exposed_to_reuse':float(np.mean([x['reused_fraction'] for x in manipulated_role if x.get('valid')])) if any(x.get('valid') for x in manipulated_role) else None,
   'mean_latency_ms':float(np.mean([r['policy_latency_ms'] for r in dr])),'median_latency_ms':float(np.median([r['policy_latency_ms'] for r in dr])),
   'p95_latency_ms':float(np.quantile([r['policy_latency_ms'] for r in dr],.95)),
   'mean_complete_selection_overhead_ms':float(np.mean([r.get('selection_overhead_ms',0)+r.get('detector_inference_ms',0) for r in dr])),
   'mean_attention_capture_ms':float(np.mean([r.get('attention_capture_ms',0) or 0 for r in dr])),
   'mean_cache_assembly_host_ms':float(np.mean([r.get('cache_assembly_cpu_ms',0) or 0 for r in dr])),
   'mean_full_refresh_latency_ms':float(np.mean([r['policy_latency_ms'] for r in dr if int(r['step'])==0])),
   'mean_selective_latency_ms':float(np.mean([r['policy_latency_ms'] for r in sel])) if sel else None,
   'episode_mean_latency_ms':float(np.mean([r['mean_latency_ms'] for r in sr])),
   'mean_total_episode_inference_seconds':float(np.mean([r['total_policy_inference_seconds'] for r in sr])),
   'peak_policy_gpu_memory_bytes':int(max((r.get('peak_gpu_memory_bytes',0) or 0) for r in dr))})
 write_csv(OUT/'scenario_results.csv',scenario);write_csv(OUT/'per_decision_metrics.csv',decision);write_csv(OUT/'role_protection_metrics.csv',role_rows);write_csv(OUT/'projection_skip_metrics.csv',skip);write_csv(OUT/'source_age_distribution.csv',age_rows)
 # Scenario-level outcome transitions are paired by task and initial state.
 outcome_rows=[]
 historical_failures={(4,0),(4,2),(7,2)}
 for tid in (4,5,7):
  for sid in (0,1,2):
   b=next(r for r in scenario if r['arm']=='baseline' and r['task_id']==tid and r['state_id']==sid)
   for arm in ARMS[1:]:
    q=next(r for r in scenario if r['arm']==arm and r['task_id']==tid and r['state_id']==sid)
    hist_success=(tid,sid) not in historical_failures
    outcome_rows.append({'arm':arm,'task_id':tid,'state_id':sid,'baseline_success':b['success'],'arm_success':q['success'],
     'recovered_baseline_failure':bool(not b['success'] and q['success']),'regressed_baseline_success':bool(b['success'] and not q['success']),
     'historical_baseline_success':hist_success,'recovered_historical_failure':bool(not hist_success and q['success']),
     'regressed_historical_success':bool(hist_success and not q['success']),
     'steps_on_common_success':q['steps'] if b['success'] and q['success'] else None,
     'arm_mean_reuse_pct':100*q['mean_actual_reuse'],'baseline_mean_reuse_pct':100*b['mean_actual_reuse']})
 write_csv(OUT/'paired_scenario_outcomes.csv',outcome_rows)
 write_csv(OUT/'configuration_summary.csv',summaries)
 # Equal-scenario paired latency deltas against the baseline arm.
 paired=[]
 for arm in ARMS[1:]:
  dif=[]
  for t in (4,5,7):
   for s in (0,1,2):
    a=next(r for r in scenario if r['arm']=='baseline' and r['task_id']==t and r['state_id']==s)
    b=next(r for r in scenario if r['arm']==arm and r['task_id']==t and r['state_id']==s)
    dif.append(b['mean_latency_ms']-a['mean_latency_ms'])
  paired.append({'comparison':arm+' minus baseline','scenario_paired_mean_latency_delta_ms':float(np.mean(dif)),'per_scenario_deltas_ms':dif})
 write_json(OUT/'latency_metrics.json',{'configuration_summary':summaries,'paired_scenario_latency':paired,
  'component_definitions':{'detector_inference_ms':'synchronized frozen-feature keypoint head including GPU-to-CPU coordinate transfer','selection_logic_ms':'E3 score calculation plus candidate filtering/ranking and mask construction; attention-ranking time is also reported as a subcomponent, not added twice','complete_selection_overhead_ms':'detector inference/transfer plus selection logic, which includes attention ranking','attention_capture_ms':'layer-15 assembled-Q/K score calculation inside selective prefill (also captured at initial full refresh)','attention_ranking_ms':'CPU stable top-fraction selection over eligible background patches','cache_assembly_host_ms':'CPU enqueue time around the rolling K/V merge calls; CUDA merge work remains included in end-to-end policy latency and is not isolated with extra synchronizations','end_to_end_ms':'full policy prefill plus action decode and all instrumentation for that arm'},
  'timing_caveat':'Separate policy rollouts have diverging trajectories. Paired statistics weight the nine scenario cells equally; they do not imply identical trajectories. Projection row omissions are not an inference speedup claim.'})
 write_json(OUT/'mask_overlap_metrics.json',{'definition':'mean per-decision token counts of component intersections/unions; selection masks from saved episodes',
  'arms':{arm:{'mean_attention_gripper_overlap':float(np.mean([r.get('attention_gripper_overlap',0) for r in decision if r['arm']==arm])),
   'mean_attention_streak_overlap':float(np.mean([r.get('attention_streak_overlap',0) for r in decision if r['arm']==arm])),
   'mean_gripper_semantic_overlap':float(np.mean([r.get('gripper_protected_count',0)-r.get('gripper_additional_count',0) for r in decision if r['arm']==arm]))} for arm in ARMS}})
 write_json(OUT/'summary.json',{'status':'complete','episode_count':len(scenario),'decision_count':len(decision),'configuration_summary':summaries,'paired_latency':paired,'paired_outcomes':outcome_rows,
  'historical_attention10_reference':{'success':'6/9','actual_visual_kv_reuse_pct':54.99,'mean_semantic_fg_coverage_pct':23.8,'mean_latency_ms':1544.42,'source_note':'published historical report; separate trajectories and hardware/timing conditions must be checked before latency comparison'}})
 make_gallery(records)
 report=['# E3 Global @0.475 — Gripper Protection and Task-Relevance Ablation','',
  '## Experimental status','',f'Completed {len(scenario)} episodes across four configurations and {len(decision)} policy decisions. This is a nine-scenario regression benchmark; each configuration follows its own diverging closed-loop trajectory.','',
  '## Results','', '| Configuration | Success | Mean steps | Semantic FG | Actual KV reuse | Mean latency |', '|---|---:|---:|---:|---:|---:|']
 for x in summaries:report.append(f"| {x['configuration']} | {x['success']} | {x['mean_steps']:.1f} | {x['mean_semantic_fg_pct']:.1f}% | {x['mean_actual_reuse_all_decisions_pct']:.1f}% | {x['mean_latency_ms']:.1f} ms |")
 report += ['', 'Actual reuse includes the initial full-refresh decision. Selective-only reuse and true omitted K/V projection rows are in `configuration_summary.csv` and `projection_skip_metrics.csv`.','',
  '## Scenario-level paired outcomes','', '| Task/state | Baseline | Gripper | Relevance 20% | Combined |','|---|---:|---:|---:|---:|']
 for tid in (4,5,7):
  for sid in (0,1,2):
   vals=[next(r for r in scenario if r['arm']==a and r['task_id']==tid and r['state_id']==sid) for a in ARMS]
   report.append(f"| {tid}/{sid} | {'success' if vals[0]['success'] else 'fail'} ({vals[0]['steps']}) | {'success' if vals[1]['success'] else 'fail'} ({vals[1]['steps']}) | {'success' if vals[2]['success'] else 'fail'} ({vals[2]['steps']}) | {'success' if vals[3]['success'] else 'fail'} ({vals[3]['steps']}) |")
 report += ['', 'Recovered and regressed baseline cells are identified in `paired_scenario_outcomes.csv`. Because trajectories diverge after actions differ, these are scenario-level outcome changes, not proof that one protection mechanism caused a recovery.','',
  '## Detector and overhead','', 'Detector architecture, frozen checkpoint hash, development-calibrated confidence threshold, held-out center error, exact/within-one-patch localization, fallback rate and 30 alignment overlays are in `detector_manifest.json`, `detector_validation.json`, and `detector_validation_overlays/`. The detector shares the already-required OpenVLA DINO feature capture and does not run a second visual backbone. The primary paper describes a lightweight ResNet Faster R-CNN keypoint detector trained on manually labeled OXE plus simulator-labeled LIBERO frames; this experiment adapts the agent-centric keypoint-and-3×3 idea but trains a small heatmap head over the already available frozen policy features instead. See [Oat-VLA paper, §3.2 and §7.1](https://arxiv.org/abs/2509.23655).','',
  '## Interpretation limits','', 'Do not infer causal recovery from a single changed scenario: the four arms are independent rollouts and their later observations diverge. The detector protection arm is compared against the same fixed E3 threshold and BG-streak-5 policy. The attention arm changes only the protection fraction from 10% to 20% of currently eligible semantic background.','',
  'Historical E3 Global BG-streak-5 @0.475 was reported as 6/9 success, 54.99% actual reuse, 23.8% mean semantic FG coverage and approximately 1544 ms mean latency, with failures at task 4/states 0 and 2 and task 7/state 2. Historical task-level comparisons are recorded in `paired_scenario_outcomes.csv`; treat them as regression context because trajectories diverge and timing comparability may differ.','',
  'Projection-row omissions measure avoided K/V rows, not net speedup. Latency includes selection and policy inference; compare current four arms by equal-scenario-weighted paired deltas.','',
  '## Visual diagnostics','', '[Browse the gallery](visual_gallery/README.md).','',
  '## Reproduction','', 'Run the persistent pipeline script `run_gripper_ablation_pipeline.sh` from the worktree. The pipeline is resumable at dataset, detector and episode boundaries.']
 (OUT/'EXPERIMENT_REPORT.md').write_text('\n'.join(report)+'\n')
 parent=OUT.parent/'EXPERIMENT_REPORT.md'
 if parent.exists():
  txt=parent.read_text(); marker='## Gripper protection and task-relevance ablation @0.475'
  section=['',marker,'',f"Completed report: [`gripper_relevance_ablation/EXPERIMENT_REPORT.md`](gripper_relevance_ablation/EXPERIMENT_REPORT.md).",'', '| Configuration | Success | Mean steps | Semantic FG | Actual reuse | Mean latency |','|---|---:|---:|---:|---:|---:|']
  for x in summaries: section.append(f"| {x['configuration']} | {x['success']} | {x['mean_steps']:.1f} | {x['mean_semantic_fg_pct']:.1f}% | {x['mean_actual_reuse_all_decisions_pct']:.1f}% | {x['mean_latency_ms']:.1f} ms |")
  if marker not in txt:parent.write_text(txt.rstrip()+'\n'+'\n'.join(section)+'\n')
 write_json(OUT/'RUN_STATUS.json',{'status':'complete_pending_publication','stage':'report_generation','completed_scenarios':36,'total_scenarios':36})
 print(json.dumps({'status':'report_generated','episodes':len(scenario),'decisions':len(decision),'summary':summaries},indent=2))
if __name__=='__main__':main()
