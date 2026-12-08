#!/usr/bin/env python3
"""Recompute source-aligned K/V errors from the saved P2 S1 arm.

This is an offline RGB replay only: no simulator actions are applied. It is
deliberately separate from the legacy P2 error table, whose cache provenance
does not match S1.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve(); ROOT=HERE.parents[4]
if str(ROOT) not in os.sys.path: os.sys.path.insert(0,str(ROOT))
P2=ROOT/"experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse"
OUT=ROOT/"experiments/kv_cache/outputs/level1_level2_execution_optimization/D_temporal_adaptive_execution"
ARM="S1_semantic_gripper_tr20"

def sha(path: Path) -> str:
 h=hashlib.sha256()
 with Path(path).open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""): h.update(b)
 return h.hexdigest()

def atomic_json(path: Path,obj):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+".tmp")
 with tmp.open("w") as f:json.dump(obj,f,indent=2,sort_keys=True,default=str);f.write("\n");f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)

def write_csv(path: Path,rows):
 if not rows:return
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+".tmp")
 with tmp.open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n");w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)

def artifact_path(raw: str) -> Path:
 p=Path(raw)
 if p.is_file():return p
 marker="/experiments/kv_cache/outputs/"
 if marker in str(p):return ROOT/"experiments/kv_cache/outputs"/str(p).split(marker,1)[1]
 return p

def summarize_delta(a,b):
 d=np.asarray(a,np.float32)-np.asarray(b,np.float32)
 return {"mean_abs":float(np.mean(np.abs(d))),"max_abs":float(np.max(np.abs(d))),
         "rel_l2":float(np.linalg.norm(d)/(np.linalg.norm(np.asarray(b,np.float32))+1e-8))}

def extract_rows(cache,visual_start,tokens):
 from experiments.kv_cache.experiments.static_reuse_experiment import cache_layers
 result={"K":[],"V":[]};ix=torch.as_tensor(np.asarray(tokens,np.int64)+int(visual_start),device=cache_layers(cache)[0][0].device,dtype=torch.long)
 for pair in cache_layers(cache):
  for name,slot in (("K",0),("V",1)):
   result[name].append(pair[slot][0].index_select(1,ix).detach().float().cpu().numpy())
 return result

def load_groups():
 with (P2/"policy_matrix/per_decision_metrics.csv").open(newline="") as f: rows=[r for r in csv.DictReader(f) if r["arm"]==ARM]
 groups={}
 for r in rows:groups.setdefault((int(r["task_id"]),int(r["state_id"])),[]).append(r)
 if len(groups)!=9:raise RuntimeError(f"Expected nine S1 trajectories, got {len(groups)}")
 for key,rs in groups.items():
  rs.sort(key=lambda x:int(x["step"]))
  if [int(r["step"]) for r in rs]!=list(range(len(rs))):raise RuntimeError(f"Noncontiguous S1 steps in {key}")
 return groups

def run(resume=True):
 if not torch.cuda.is_available():raise RuntimeError("CUDA is required for S1 source-aligned K/V replay")
 from experiments.kv_cache.experiments.e3_global_hybrid_r5 import e3_bg_streak5 as core
 from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import AdaptiveRollingKVSkip
 from experiments.kv_cache.experiments.stage4a_oracle_free_attention import _policy_call
 from experiments.kv_cache.experiments.stage3c_oracle_task_relevance import RefreshAttentionSidecar
 from experiments.kv_cache.experiments.static_reuse_experiment import clone_prefill_cache
 from experiments.kv_cache.experiments.closed_loop_language_kv_reuse import seed_everything
 groups=load_groups()
 model,processor,dino,runtime=core.base.load_components()
 dino.blocks[23].load_state_dict(runtime["e3_payload"]["block"],strict=True)
 if int(runtime["e3_payload"].get("epoch",-1))!=26:raise RuntimeError("S1 E3 checkpoint must be epoch 26")
 key=core.base.resolve_unnorm_key(model,"libero_spatial");device=torch.device("cuda:0")
 matrix_sha=sha(P2/"policy_matrix/per_decision_metrics.csv")
 config={"source_arm":ARM,"source_manifest_sha256":matrix_sha,"e3_checkpoint_sha256":core.base.E3_SHA,
         "target_sampling":"six deterministic evenly spaced targets per saved trajectory, excluding step zero",
         "replay":"saved S1 RGB and exact S1 fresh masks; no simulator actions applied",
         "error_decomposition":"context=stored_S1_KV(source)-Fresh_KV(source); temporal=Fresh_KV(source)-Fresh_KV(target); total=stored_S1_KV(source)-Fresh_KV(target)",
         "seed":7,"precision":"validated runtime","source_code_sha256":sha(HERE)}
 fingerprint=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
 all_rows=[];summaries=[];OUT.mkdir(parents=True,exist_ok=True)
 for (task_id,state_id),records in sorted(groups.items()):
  out_json=OUT/"s1_kv_replay"/f"task{task_id}_state{state_id}.json"
  replay_npz=OUT/"replay"/f"task{task_id}_state{state_id}.npz"
  replay_meta=replay_npz.with_suffix(".json")
  if resume and out_json.is_file():
   saved=json.loads(out_json.read_text())
   if saved.get("status")=="complete" and saved.get("run_fingerprint")==fingerprint and replay_npz.is_file() and replay_meta.is_file():
    all_rows.extend(saved["token_error_rows"]);summaries.append(saved["trajectory_summary"]);continue
  if resume and out_json.is_file():
   saved=json.loads(out_json.read_text())
   if saved.get("status")=="complete" and saved.get("run_fingerprint")==fingerprint:
    all_rows.extend(saved["token_error_rows"]);summaries.append(saved["trajectory_summary"]);continue
  n=len(records);targets=np.unique(np.linspace(1,max(1,n-1),6).round().astype(np.int64))
  target_info={};needed_source={}
  for step in targets:
   row=records[int(step)];p=artifact_path(row["diagnostic_artifact"])
   with np.load(p,allow_pickle=False) as z:
    src=np.asarray(z["source_steps"],np.int32);reuse=~np.asarray(z["fresh_mask"],bool)
   tokens=np.flatnonzero(reuse&(src<int(step)))
   target_info[int(step)]={"record":row,"source_steps":src,"tokens":tokens}
   for token in tokens:needed_source.setdefault(int(src[token]),set()).add(int(token))
  needed_fresh_steps=set(needed_source)|set(target_info)
  task,_,env=core.make_env_and_task(task_id);description=task.language;env.close()
  prompt=f"In: What action should the robot take to {description.lower()}?\nOut:"
  seed_everything(7);rolling=None;layout=None;tracked=np.full(256,-1,np.int32);last_attention=None
  hybrid_source={};fresh_source={};errors=[];action_match=0;source_match=0;step_count=0
  attention_match=0;attention_checks=0;collected={name:[] for name in ("attention_used","attention_after","drift","semantic_fg","gripper","streak_due","original_attention","fresh","reuse","source_steps","temporal_similarity","role_occupancy","role_valid","detector_fallback","action_tokens","steps")}
  for step,row in enumerate(records):
   p=artifact_path(row["diagnostic_artifact"])
   expected=row.get("diagnostic_artifact_sha256","")
   if expected and sha(p)!=expected:raise RuntimeError(f"P2 S1 artifact checksum mismatch: {p}")
   with np.load(p,allow_pickle=False) as z:
    rgb=np.asarray(z["policy_input_rgb"],np.uint8);mask=np.asarray(z["fresh_mask"],bool)
    recorded=np.asarray(z["source_steps"],np.int32);saved_action=np.asarray(z["action_token_ids"],np.int64)
    semantic=np.asarray(z["semantic_fg"],bool);grip=np.asarray(z["gripper_mask"],bool)
    streak=np.asarray(z["bg_streak_refresh"],bool);old_attention=np.asarray(z["attention_protected"],bool)
    temporal_sim=np.asarray(z["temporal_similarity"],np.float32);role_occ=np.asarray(z["oracle_role_occupancy"],np.float32)
    role_valid=np.asarray(z["oracle_role_valid"],bool);fallback=bool(z["detector_fallback"])
   if rgb.shape!=(224,224,3) or any(x.shape!=(256,) for x in (mask,recorded,semantic,grip,streak,old_attention,temporal_sim)):
    raise RuntimeError(f"Bad saved S1 alignment at {p}")
   attention_used=np.zeros(256,np.float32) if last_attention is None else last_attention.copy()
   if rolling is None:
    if not mask.all() or old_attention.any():raise RuntimeError(f"S1 first frame is not a full refresh in {task_id}/{state_id}")
    sidecar=RefreshAttentionSidecar(model)
    pred,_,_=_policy_call(model,processor,rgb,prompt,device,key,sidecar,monitor=False)
    if sidecar.scores is None or np.asarray(sidecar.scores).shape!=(256,):raise RuntimeError("S1 initial attention capture missing")
    current_attention=np.asarray(sidecar.scores,np.float32)
    rolling=clone_prefill_cache(pred["cache"]);layout=dict(pred["layout"]);tracked[:]=step
   else:
    # A detector fallback is an unconditional full refresh in the source S1
    # runner; it bypasses attention selection and records an empty attention
    # protection mask. Reproduce that branch before validating the saved mask.
    if fallback:
     expected_attention=np.zeros(256,dtype=bool)
    else:
     expected_attention,_=core.base.protect_top_background(last_attention,semantic|grip,0.20)
    attention_checks+=1;attention_match+=int(np.array_equal(expected_attention,old_attention))
    if not np.array_equal(expected_attention,old_attention):raise RuntimeError(f"S1 attention selection mismatch at {task_id}/{state_id}/{step}")
    expected_fresh=np.ones(256,bool) if fallback else semantic|grip|old_attention|streak
    if not np.array_equal(expected_fresh,mask):raise RuntimeError(f"S1 refresh union mismatch at {task_id}/{state_id}/{step}")
    manager=AdaptiveRollingKVSkip(model,rolling,layout,capture_attention=True);manager.set_mask(mask)
    pred,_,_=_policy_call(model,processor,rgb,prompt,device,key,manager,monitor=False)
    manager.validate(pred["cache"]);rolling=clone_prefill_cache(pred["cache"]);tracked[mask]=step
    if manager.scores is None or np.asarray(manager.scores).shape!=(256,):raise RuntimeError("S1 assembled attention capture missing")
    current_attention=np.asarray(manager.scores,np.float32)
   if not np.array_equal(tracked,recorded):raise RuntimeError(f"S1 source map mismatch task{task_id}/state{state_id}/step{step}")
   source_match+=1;step_count+=1
   action_match+=int(np.array_equal(np.asarray(pred["action_token_ids"],np.int64),saved_action))
   if not np.isfinite(current_attention).all() or not np.isfinite(temporal_sim).all():raise RuntimeError("Nonfinite S1 attention/drift signal")
   # The next decision consumes attention from this decision, even when this
   # frame is not one of the sparse K/V error sampling targets below.
   last_attention=current_attention
   for name,value in (("attention_used",attention_used),("attention_after",current_attention),("drift",1.0-temporal_sim),
       ("semantic_fg",semantic),("gripper",grip),("streak_due",streak),("original_attention",old_attention),
       ("fresh",mask),("reuse",~mask),("source_steps",recorded),("temporal_similarity",temporal_sim),
       ("role_occupancy",role_occ),("role_valid",role_valid),("detector_fallback",np.asarray(fallback)),
       ("action_tokens",saved_action),("steps",np.asarray(step,np.int32))):collected[name].append(value)
   if step in needed_source:
    tokens=np.asarray(sorted(needed_source[step]),np.int64)
    got=extract_rows(pred["cache"],layout["visual"][0],tokens)
    for j,tok in enumerate(tokens):hybrid_source[(step,int(tok))]={kind:[x[:,j,:].copy() for x in vals] for kind,vals in got.items()}
   if step in needed_fresh_steps:
    tokens=np.asarray(sorted(set(needed_source.get(step,set()))|set(target_info.get(step,{}).get("tokens",[]))),np.int64)
    if tokens.size:
     full,_,_=_policy_call(model,processor,rgb,prompt,device,key,None,monitor=False)
     got=extract_rows(full["cache"],layout["visual"][0],tokens)
     for j,tok in enumerate(tokens):fresh_source[(step,int(tok))]={kind:[x[:,j,:].copy() for x in vals] for kind,vals in got.items()}
   if step not in target_info:continue
   target=target_info[step];tokens=target["tokens"]
   current=extract_rows(pred["cache"],layout["visual"][0],tokens) if tokens.size else {"K":[],"V":[]}
   for j,tok in enumerate(tokens):
    src=int(target["source_steps"][tok]);skey=(src,int(tok));tkey=(step,int(tok))
    if skey not in hybrid_source or skey not in fresh_source or tkey not in fresh_source:
     raise RuntimeError(f"Missing S1 source/current K/V target={step}, source={src}, token={tok}")
    record={"task_id":task_id,"state_id":state_id,"target_step":step,"source_step":src,"source_age":step-src,"token":int(tok),"is_reused":True}
    for kind in ("K","V"):
     ctx=[];tem=[];tot=[]
     for li in range(len(hybrid_source[skey][kind])):
      hs=hybrid_source[skey][kind][li];fs=fresh_source[skey][kind][li];ft=fresh_source[tkey][kind][li]
      if not np.array_equal(current[kind][li][:,j,:],hs):raise RuntimeError(f"S1 stored source mutated: {kind} token {tok} step {step}")
      ctx.append(summarize_delta(hs,fs));tem.append(summarize_delta(fs,ft));tot.append(summarize_delta(hs,ft))
     for term,vals in (("context",ctx),("temporal",tem),("total",tot)):
      record[f"{kind}_{term}_mean_abs"]=float(np.mean([x["mean_abs"] for x in vals]))
      record[f"{kind}_{term}_max_abs"]=float(np.max([x["max_abs"] for x in vals]))
      record[f"{kind}_{term}_rel_l2_mean"]=float(np.mean([x["rel_l2"] for x in vals]))
      record[f"{kind}_{term}_mean_abs_by_layer"]=json.dumps([x["mean_abs"] for x in vals])
    errors.append(record)
   if step_count%40==0:atomic_json(OUT/"RUN_STATUS.json",{"status":"running","stage":"S1_source_aligned_kv_error_replay","active_scenario":{"task_id":task_id,"state_id":state_id},"active_step":step,"target_steps":targets.tolist(),"action_exact_so_far":action_match,"source_maps_exact_so_far":source_match,"updated_unix":time.time(),"run_fingerprint":fingerprint,"resume_command":f"python {HERE} --resume"})
  arrays={k:np.stack(v,axis=0) for k,v in collected.items()}
  replay_npz.parent.mkdir(parents=True,exist_ok=True);tmp=replay_npz.with_suffix(".npz.tmp")
  with tmp.open("wb") as f:np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
  os.replace(tmp,replay_npz)
  atomic_json(replay_meta,{"status":"complete","task_id":task_id,"state_id":state_id,"steps":n,
      "action_exact_count":action_match,"baseline_attention_exact_count":attention_match,
      "baseline_attention_checks":attention_checks,"run_fingerprint":fingerprint,"artifact_sha256":sha(replay_npz)})
  summary={"task_id":task_id,"state_id":state_id,"steps":n,"sampled_target_steps":targets.tolist(),"reused_source_target_tokens":len(errors),"source_map_exact":source_match,"action_exact":action_match,"attention_exact":attention_match,"attention_checks":attention_checks}
  atomic_json(out_json,{"status":"complete","run_fingerprint":fingerprint,"trajectory_summary":summary,"token_error_rows":errors})
  all_rows.extend(errors);summaries.append(summary)
  write_csv(OUT/"S1_source_aligned_kv_token_errors.csv",all_rows)
  write_csv(OUT/"S1_kv_replay_trajectory_summary.csv",summaries)
  atomic_json(OUT/"RUN_STATUS.json",{"status":"running","stage":"S1_source_aligned_kv_error_replay","completed_scenarios":len(summaries),"target_scenarios":9,"last_completed_scenario":summary,"updated_unix":time.time(),"run_fingerprint":fingerprint,"resume_command":f"python {HERE} --resume"})
 result={"status":"complete","source_arm":ARM,"scenario_count":len(summaries),"target_frame_count":sum(len(x["sampled_target_steps"]) for x in summaries),"source_target_token_pairs":len(all_rows),"source_maps_exact":sum(x["source_map_exact"] for x in summaries),"attention_exact":sum(x["attention_exact"] for x in summaries),"attention_checks":sum(x["attention_checks"] for x in summaries),"steps_replayed":sum(x["steps"] for x in summaries),"action_exact_frames":sum(x["action_exact"] for x in summaries),"run_fingerprint":fingerprint,"no_simulator_actions":True,"output_csv":str(OUT/"S1_source_aligned_kv_token_errors.csv")}
 atomic_json(OUT/"S1_kv_error_replay_validation.json",result);atomic_json(OUT/"RUN_STATUS.json",{"status":"s1_kv_error_replay_complete","stage":"S1_source_aligned_kv_error_replay","summary":result,"updated_unix":time.time()})
 atomic_json(OUT/"replay_validation.json",{"status":"complete","scenario_count":result["scenario_count"],
     "step_count":result["steps_replayed"],"action_token_exact_fraction":result["action_exact_frames"]/max(1,result["steps_replayed"]),
     "saved_attention_selection_exact_fraction":result["attention_exact"]/max(1,result["attention_checks"]),
     "saved_attention_selection_exact_count":result["attention_exact"],"saved_attention_selection_checks":result["attention_checks"],
     "source_arm":ARM,"run_fingerprint":fingerprint,"diagnostic_not_closed_loop":True,
     "no_simulator_actions":True})
 return result

if __name__=="__main__":
 ap=argparse.ArgumentParser();ap.add_argument("--resume",action="store_true");args=ap.parse_args();print(json.dumps(run(resume=args.resume),indent=2))
