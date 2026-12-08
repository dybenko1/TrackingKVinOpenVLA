#!/usr/bin/env python3
"""Execute one preselected, budget-matched D1 or D2 regression candidate."""
from __future__ import annotations
import argparse,csv,hashlib,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve();ROOT=HERE.parents[4]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
OUT=ROOT/"experiments/kv_cache/outputs/level1_level2_execution_optimization/D_temporal_adaptive_execution"
TASKS,STATES=(4,5,7),(0,1,2)

def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()

def atomic(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+".tmp")
 with tmp.open("w") as f:json.dump(obj,f,indent=2,sort_keys=True,default=str);f.write("\n");f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)

def write_csv(path,rows):
 if not rows:return
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+".tmp")
 with tmp.open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n");w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--kind",choices=("d1","d2"),required=True)
 ap.add_argument("--alpha",type=float);ap.add_argument("--ordering",choices=("attention_only","drift_only","combined"))
 ap.add_argument("--resume",action="store_true");ap.add_argument("--smoke",action="store_true");a=ap.parse_args()
 if a.kind=="d1" and (a.alpha is None or not 0<=a.alpha<=1):ap.error("D1 requires --alpha in [0,1]")
 if a.kind=="d2" and a.ordering is None:ap.error("D2 requires --ordering")
 from experiments.kv_cache.experiments.e3_global_hybrid_r5 import e3_bg_streak5 as core
 from experiments.kv_cache.experiments.level1_level2_execution_optimization import run_level1_live as level1
 from experiments.kv_cache.experiments.level1_level2_execution_optimization import hidden_state_skip as hidden
 from experiments.kv_cache.experiments.level1_level2_execution_optimization.inplace_kv_cache import InPlaceRollingKVCache
 from experiments.kv_cache.experiments.level1_level2_execution_optimization.fast_inference import fast_policy_call_with_ids,shallow_prefill_cache
 from experiments.kv_cache.experiments.level1_level2_execution_optimization.phase_d_policy import d1_budget_matched_choice,d2_priority,source_aligned_drift
 from experiments.kv_cache.experiments.e3_global_hybrid_r5.gripper_relevance_ablation import GripperKeypointHead,select_tokens,gripper_protection_mask
 from experiments.kv_cache.experiments.e3_global_hybrid_r5.p4_execution_optimization import PersistentRollingBufferPool
 from experiments.kv_cache.experiments.closed_loop_language_kv_reuse import seed_everything
 from experiments.kv_analysis.experiments.extract_libero_image import DEFAULT_STEP_ACTION
 from experiments.kv_cache.experiments.stage3e_attention_relevance import protect_top_background

 if not torch.cuda.is_available():raise RuntimeError("CUDA required for D candidate episodes")
 model,processor,dino,runtime,head,detector_conf,detector_manifest,alignment=level1.load_models(core,GripperKeypointHead)
 if alignment.get("status")!="passed":raise RuntimeError("S1 spatial alignment validation did not pass")
 device=torch.device("cuda:0");key=runtime["unnorm_key"]
 name=(f"D1_alpha_{a.alpha:.2f}" if a.kind=="d1" else f"D2_{a.ordering}")
 run_dir=OUT/"closed_loop"/name;run_dir.mkdir(parents=True,exist_ok=True)
 config={"phase":"D1_budget_matched" if a.kind=="d1" else "D2_layer_ordering","candidate":name,
  "source_arm":"S1_semantic_gripper_tr20","E3_checkpoint_sha256":level1.E3_SHA,
  "detector_sha256":detector_manifest["sha256"],"threshold":.475,"attention_fraction":.20,
  "bg_streak_limit":5,"seed":7,"horizon":220,"settling_steps":10,"scenarios":[{"task_id":t,"state_id":s} for t in TASKS for s in STATES],
  "alpha":a.alpha if a.kind=="d1" else None,"ordering":a.ordering if a.kind=="d2" else None,
  "schedule":"none (D1 uses Level-1 S1); C2 ((2,.25),(6,.50),(9,.75),(11,1.0))" if a.kind=="d2" else None,
  "runtime":"same validated Level-1 in-place S1 or C2 manager; no extra DINO forward; previous-step layer15 attention",
  "source_hashes":{"runner":sha(HERE),"phase_d_policy":sha(HERE.parent/"phase_d_policy.py"),"level1":sha(HERE.parent/"run_level1_live.py"),"hidden":sha(HERE.parent/"hidden_state_skip.py")}}
 config["run_fingerprint"]=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest();atomic(run_dir/"configuration.json",config)
 detector_module=type("DetectorOps",(),{"select_tokens":select_tokens,"gripper_protection_mask":gripper_protection_mask})
 if a.kind=="d1":
  patch=level1.install_runtime(core,detector_module,head,detector_conf,PersistentRollingBufferPool,InPlaceRollingKVCache,fast_policy_call_with_ids,shallow_prefill_cache,smoke=False)
  original_manager=core.AdaptiveRollingKVSkip;runtime_restore=patch["restore"]
 else:
  from experiments.kv_cache.experiments.level1_level2_execution_optimization import run_level2_hidden_state as level2
  patch,_=level2.prep_runtime(core,level1,hidden,"c2",model,processor,dino,runtime,head,detector_conf,
      InPlaceRollingKVCache,fast_policy_call_with_ids,shallow_prefill_cache,smoke=False,diagnostic_snapshot=False,out_dir=run_dir)
  original_manager=patch["original_manager"];runtime_restore=patch["patch"]["restore"]
  hidden_factory=core.AdaptiveRollingKVSkip
  def d2_manager_factory(*args,**kwargs):
   manager=hidden_factory(*args,**kwargs)
   manager.relevance_provider=lambda:level1.ACTIVE.get("latest_priority",np.zeros(256,np.float32))
   return manager
  core.AdaptiveRollingKVSkip=d2_manager_factory

 # Passively read the exact block23 input in the already-running DINO forward.
 parent_tap=core.E3Block24Tap
 class DriftTap(parent_tap):
  def __enter__(self):
   def before(_module,inputs):
    x=inputs[0]
    if x.ndim!=3 or x.shape[1:]!=(261,1024):raise RuntimeError(f"Unexpected block23 input: {tuple(x.shape)}")
    level1.ACTIVE["current_block23"]=x[:,5:,:].detach().float().cpu().numpy()[0].copy()
   self.block23_handle=self.dino.blocks[23].register_forward_pre_hook(before)
   return super().__enter__()
  def __exit__(self,*exc):
   if getattr(self,"block23_handle",None) is not None:self.block23_handle.remove()
   return super().__exit__(*exc)
 core.E3Block24Tap=DriftTap

 base_choose=core.choose_mask
 if a.kind=="d1":
  def choose(features,projected,attention,prior_streak):
   started=time.perf_counter();current=level1.ACTIVE.get("current_block23");source=level1.ACTIVE.get("source_block23")
   if current is None or source is None:raise RuntimeError("D1 requires passive current and actual source block23 features")
   drift=source_aligned_drift(current,source)
   scores=core.current_e3_probabilities(features,projected)
   det=level1.ACTIVE.get("latest_detection") or {"valid":False,"mask":np.zeros(256,bool),"fallback":True}
   choice=d1_budget_matched_choice(scores,prior_streak,attention,drift,det.get("mask",np.zeros(256,bool)),
      detection_valid=bool(det.get("valid",False)),alpha=float(a.alpha),threshold=.475,attention_fraction=.20,
      streak_limit=5,top_background_fn=protect_top_background)
   choice["d1"].update({"step":int(level1.ACTIVE.get("d1_step",1)),"mean_drift":float(drift.mean()),
      "mean_relevance":float(np.mean(attention)) if attention is not None else None,
      "semantic_fg_count":int(choice["foreground"].sum()),"gripper_count":int(choice["gripper_protected"].sum()),
      "streak_due_count":int(choice["bg_streak_refresh"].sum())})
   level1.ACTIVE["latest_d1_choice"]=choice["d1"]
   level1.ACTIVE["latest_selection"]={"mask_counts":dict(choice["counts"]),"selection_ms":(time.perf_counter()-started)*1000.,"attention_ranking_ms":0.}
   return scores,choice
  core.choose_mask=choose
 else:
  def choose_d2(features,projected,attention,prior_streak):
   scores,choice=base_choose(features,projected,attention,prior_streak)
   current=level1.ACTIVE.get("current_block23");source=level1.ACTIVE.get("source_block23")
   if current is None or source is None:raise RuntimeError("D2 requires passive current and source block23 features")
   drift=source_aligned_drift(current,source);eligible=np.asarray(choice["reused"],bool)
   rel=np.zeros(256,np.float32) if attention is None else np.asarray(attention,np.float32)
   priority=d2_priority(rel,drift,eligible,ordering=a.ordering)
   level1.ACTIVE["latest_priority"]=priority
   level1.ACTIVE["latest_d2_choice"]={"step":int(level1.ACTIVE.get("d2_step",1)),"ordering":a.ordering,
     "eligible_count":int(eligible.sum()),"mean_drift":float(drift[eligible].mean()) if eligible.any() else 0.,
     "mean_relevance":float(rel[eligible].mean()) if eligible.any() else 0.,
     "priority_mean":float(priority[eligible].mean()) if eligible.any() else 0.}
   return scores,choice
  core.choose_mask=choose_d2

 base_policy=core._policy_call
 def policy_call(model_,processor_,image,prompt,device_,key_,intervention=None,monitor=True):
  pred,elapsed,rows=base_policy(model_,processor_,image,prompt,device_,key_,intervention,monitor)
  cur=level1.ACTIVE.get("current_block23")
  if cur is None:raise RuntimeError("Passive block23 tap did not run exactly once")
  source=level1.ACTIVE.get("source_block23")
  if source is None:source=cur.copy()
  else:
   mask=np.asarray(getattr(intervention,"mask",np.ones(256,bool)),bool)
   source[mask]=cur[mask]
  level1.ACTIVE["source_block23"]=source
  scores=getattr(intervention,"scores",None)
  if scores is not None:level1.ACTIVE["latest_attention"]=np.asarray(scores,np.float32).copy()
  diag=(level1.ACTIVE.get("latest_d1_choice") if a.kind=="d1" else level1.ACTIVE.get("latest_d2_choice"))
  level1.ACTIVE.setdefault("phase_d_decisions",[]).append({"step":len(level1.ACTIVE["phase_d_decisions"]),**(diag or {}),
      "action_tokens":list(pred["action_token_ids"]),"policy_latency_ms":float(elapsed)})
  if a.kind=="d1":level1.ACTIVE["d1_step"]=len(level1.ACTIVE["phase_d_decisions"])
  else:level1.ACTIVE["d2_step"]=len(level1.ACTIVE["phase_d_decisions"])
  level1.ACTIVE["latest_d1_choice"]=None;level1.ACTIVE["latest_d2_choice"]=None
  return pred,elapsed,rows
 core._policy_call=policy_call

 core.THRESHOLD=.475;core.ATTENTION_FRACTION=.20;core.TASK_RELEVANCE_ENABLED=True
 completed=[]
 def init_episode_state():
  if a.kind=="d1":
   level1.ACTIVE.clear();level1.ACTIVE.update({"arm":name,"arm_config":{"fresh":False,"clone_prefill":False,"manager":"inplace"},
    "inplace_store":InPlaceRollingKVCache(32),"buffer_pool":None,"call_extras":[],"outside_cache_clone_ms":[],"latest_attention":None,
    "head":head,"detector_threshold":detector_conf,"source_block23":None,"current_block23":None,"d1_step":0,"phase_d_decisions":[]})
  else:
   level1.ACTIVE.update({"arm":name,"latest_attention":None,"latest_priority":np.zeros(256,np.float32),"source_block23":None,"current_block23":None,"d2_step":0,"phase_d_decisions":[],"inplace_store":InPlaceRollingKVCache(32),"buffer_pool":None,"call_extras":[],"outside_cache_clone_ms":[],"latest_hidden_manager":None,"head":head,"detector_threshold":detector_conf})
  level1.ACTIVE["latest_priority"]=np.zeros(256,np.float32)
 try:
  if a.smoke:
   init_episode_state();smoke_dir=OUT/"validation"/name;smoke_fp=hashlib.sha256((config["run_fingerprint"]+"|six_step_smoke").encode()).hexdigest()
   core.OUT=smoke_dir;core.DIAGNOSTIC_DIR=None;core.RUN_FINGERPRINT=smoke_fp;core.ARMS=(name+"_smoke",)
   episode=core.run_episode(4,0,model,processor,dino,runtime,smoke_steps=6)
   extras=list(level1.ACTIVE.get("call_extras",[]));diags=list(level1.ACTIVE.get("phase_d_decisions",[]))
   if len(episode["records"])!=6 or len(extras)!=6 or len(diags)!=6:raise RuntimeError("D candidate live smoke did not produce six aligned policy decisions")
   if episode["records"][0]["refresh_reason"]!="initial_full_refresh":raise RuntimeError("D candidate smoke step zero was not fully fresh")
   if any(len(r["fresh_indices"])+len(r["reused_indices"])!=256 for r in episode["records"]):raise RuntimeError("D candidate mask partition is invalid")
   if a.kind=="d1":
    selected=[x for x in diags[1:] if x.get("matched_optional_budget") is not None]
    if not selected or any(int(x["optional_selected_count"])!=int(x["matched_optional_budget"]) for x in selected):raise RuntimeError("D1 smoke violated matched optional refresh budget")
   else:
    boundary_layers=[]
    for extra in extras[1:]:
     rec=extra.get("hidden_state_boundary_records",[])
     boundary_layers.append(sorted(int(x["layer"]) for x in rec))
    if not boundary_layers or any(x!=[2,6,9,11] for x in boundary_layers):raise RuntimeError(f"D2 smoke did not execute all progressive C2 boundaries: {boundary_layers}")
   reference=json.loads((OUT.parent/"B_level1_true_inplace/episodes/B3_S1_true_inplace/task4_state0.json").read_text())
   full_action_exact=(episode["records"][0]["action_token_ids"]==reference["records"][0]["action_token_ids"])
   if not full_action_exact:raise RuntimeError("D candidate full-refresh action parity against B3 failed")
   validation={"status":"passed","candidate":name,"six_steps":6,"initial_full_refresh":True,
    "full_refresh_action_token_exact_vs_B3":full_action_exact,"mask_partition_valid":True,
    "phase_d_decision_records":len(diags),"checkpoint_sha256":level1.E3_SHA,
    "kind_specific_validation":"budget matched at each valid D1 decision" if a.kind=="d1" else {"C2_boundary_layers_per_selective_step":boundary_layers},
    "run_fingerprint":smoke_fp,"diagnostic_only_no_full_matrix":True}
   atomic(smoke_dir/"smoke_validation.json",validation);atomic(OUT/"RUN_STATUS.json",{"status":"smoke_passed","stage":"D_live_smoke","candidate":name,"validation":validation,"updated_unix":time.time()})
   print(json.dumps(validation,indent=2));return
  for task_id in TASKS:
   for state_id in STATES:
    ep_path=run_dir/"episodes"/f"task{task_id}_state{state_id}.json"
    ep_fp=hashlib.sha256(f"{config['run_fingerprint']}|task{task_id}|state{state_id}".encode()).hexdigest()
    if a.resume and ep_path.is_file():
     old=json.loads(ep_path.read_text())
     if old.get("status")=="complete" and old.get("run_fingerprint")==ep_fp:
      completed.append(old)
      scenario_rows=[{"candidate":name,"task_id":e["task_id"],"state_id":e["state_id"],"success":e["success"],"steps":e["steps"],"mean_latency_ms":float(np.mean([r["policy_latency_ms"] for r in e["records"]])),"reuse_coverage":float(np.mean([r["actual_reuse_coverage"] for r in e["records"]]))} for e in completed]
      decision_rows=[{"candidate":name,"task_id":e["task_id"],"state_id":e["state_id"],"success":e["success"],"steps":e["steps"],"decision":r["step"],"policy_latency_ms":r["policy_latency_ms"],"reuse_coverage":r["actual_reuse_coverage"],"fresh_union_count":r["fresh_union_count"],"semantic_fg_count":r["semantic_fg_count"],"k_rows_skipped":r["k_projection_rows_skipped"],"v_rows_skipped":r["v_projection_rows_skipped"],"token_age_max":r["token_age_max"]} for e in completed for r in e["records"]]
      write_csv(run_dir/"per_decision_metrics.csv",decision_rows);write_csv(run_dir/"scenario_results.csv",scenario_rows);continue
    init_episode_state()
    core.OUT=run_dir;core.DIAGNOSTIC_DIR=None;core.RUN_FINGERPRINT=ep_fp;core.ARMS=(name,)
    atomic(OUT/"RUN_STATUS.json",{"status":"running","stage":"closed_loop_candidate","candidate":name,
      "completed_episodes":len(completed),"target_episodes":9,"active_scenario":{"task_id":task_id,"state_id":state_id},
      "run_fingerprint":config["run_fingerprint"],"worker_pid":os.getpid(),"updated_unix":time.time(),"resume_command":f"python {HERE} --kind {a.kind} --alpha {a.alpha}" if a.kind=="d1" else f"python {HERE} --kind d2 --ordering {a.ordering}"})
    episode=core.run_episode(task_id,state_id,model,processor,dino,runtime)
    diagnostics=list(level1.ACTIVE["phase_d_decisions"])
    if len(diagnostics)!=len(episode["records"]):raise RuntimeError("Phase D decision diagnostics mismatch episode records")
    episode.update({"status":"complete","candidate":name,"run_fingerprint":ep_fp,"phase_d_decisions":diagnostics})
    atomic(ep_path,episode);completed.append(episode)
    decision_rows=[{"candidate":name,"task_id":e["task_id"],"state_id":e["state_id"],"success":e["success"],"steps":e["steps"],"decision":row["step"],"policy_latency_ms":row["policy_latency_ms"],"reuse_coverage":row["actual_reuse_coverage"],"fresh_union_count":row["fresh_union_count"],"semantic_fg_count":row["semantic_fg_count"],"k_rows_skipped":row["k_projection_rows_skipped"],"v_rows_skipped":row["v_projection_rows_skipped"],"token_age_max":row["token_age_max"]} for e in completed for row in e["records"]]
    scenario_rows=[{"candidate":name,"task_id":e["task_id"],"state_id":e["state_id"],"success":e["success"],"steps":e["steps"],"mean_latency_ms":float(np.mean([r["policy_latency_ms"] for r in e["records"]])),"reuse_coverage":float(np.mean([r["actual_reuse_coverage"] for r in e["records"]]))} for e in completed]
    write_csv(run_dir/"per_decision_metrics.csv",decision_rows);write_csv(run_dir/"scenario_results.csv",scenario_rows)
    if a.kind=="d1":level1.ACTIVE["d1_step"]=0
    else:level1.ACTIVE["d2_step"]=0
   # per scenario loop continuation
  success=sum(bool(e["success"]) for e in completed)
  flat=[r for e in completed for r in e["records"]]
  summary={"status":"complete","candidate":name,"scenario_count":len(completed),"successes":success,
   "mean_steps":float(np.mean([e["steps"] for e in completed])),"mean_reuse_coverage_all_decisions":float(np.mean([r["actual_reuse_coverage"] for r in flat])),
   "mean_policy_latency_ms":float(np.mean([r["policy_latency_ms"] for r in flat])),"actual_k_projection_rows_skipped":sum(int(r["k_projection_rows_skipped"]) for r in flat),
   "actual_v_projection_rows_skipped":sum(int(r["v_projection_rows_skipped"]) for r in flat),"scenario_results":[{"task_id":e["task_id"],"state_id":e["state_id"],"success":e["success"],"steps":e["steps"]} for e in completed],"run_fingerprint":config["run_fingerprint"]}
  atomic(run_dir/"summary.json",summary);atomic(OUT/"RUN_STATUS.json",{"status":"complete","stage":"closed_loop_candidate","candidate":name,"summary":summary,"updated_unix":time.time()})
  print(json.dumps(summary,indent=2))
 finally:
  if a.kind=="d2":core.AdaptiveRollingKVSkip=original_manager
  runtime_restore()

if __name__=="__main__":main()
