#!/usr/bin/env python3
"""Persistent Phase D continuation, gated on complete Level 2 results."""
from __future__ import annotations
import json,os,subprocess,sys,time
from pathlib import Path

HERE=Path(__file__).resolve();ROOT=HERE.parents[4]
OUT=ROOT/"experiments/kv_cache/outputs/level1_level2_execution_optimization"
LOG=OUT/"logs/phase_d_continuation.log"
STATUS=OUT/"phase_d_pipeline_status.json"
PARENT_STATUS=OUT/"persistent_pipeline_status.json"
C_STATUS=OUT/"C_level2_hidden_state_skipping/RUN_STATUS.json"
D_OUT=OUT/"D_temporal_adaptive_execution"
D_SOURCE=HERE.parent/"phase_d_temporal.py"
D_KV=HERE.parent/"phase_d_kv_error_replay.py"

def read(path):
 try:return json.loads(path.read_text())
 except Exception:return {}

def atomic(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+".tmp")
 with tmp.open("w") as f:json.dump(obj,f,indent=2,sort_keys=True,default=str);f.write("\n");f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)

def log(msg):
 LOG.parent.mkdir(parents=True,exist_ok=True)
 with LOG.open("a") as f:f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime())} UTC] {msg}\n");f.flush();os.fsync(f.fileno())

def run(label,command,attempts=2):
 last=None
 for n in range(1,attempts+1):
  atomic(STATUS,{"status":"running","stage":label,"attempt":n,"worker_pid":os.getpid(),"command":command,"updated_unix":time.time(),"log_path":str(LOG)})
  log(f"START {label} attempt {n}/{attempts}: {' '.join(command)}")
  with LOG.open("a") as f:p=subprocess.run(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
  last=p.returncode;log(f"END {label} attempt {n}/{attempts}: exit={last}")
  if last==0:return
 raise RuntimeError(f"{label} failed after {attempts} resumable attempts, rc={last}")

def main():
 LOG.parent.mkdir(parents=True,exist_ok=True)
 atomic(STATUS,{"status":"waiting","stage":"wait_for_C","worker_pid":os.getpid(),"updated_unix":time.time(),"log_path":str(LOG)})
 while True:
  parent=read(PARENT_STATUS);c=read(C_STATUS)
  if c.get("status")=="complete" and int(c.get("completed_episodes",0))==18:break
  if parent.get("status")=="failed_resumable":
   atomic(STATUS,{"status":"blocked_resumable","stage":"wait_for_C","reason":"Primary persistent B/A/C supervisor reported recoverable failure; D remains gated.","parent_status":parent,"C_status":c,"updated_unix":time.time(),"resume_command":f"python {HERE}"});log("C supervisor failure detected; will not overlap GPU work");return 2
  if parent.get("status")=="complete_C_D_pending" and c.get("status")!="complete":
   atomic(STATUS,{"status":"blocked_resumable","stage":"wait_for_C","reason":"Supervisor stopped but C is not complete; D remains gated.","parent_status":parent,"C_status":c,"updated_unix":time.time(),"resume_command":f"python {HERE}"});return 2
  time.sleep(30)
 log("C completed 18/18 episodes; starting source-specific S1 D replay")
 run("D_source_and_runtime_preflight",[sys.executable,str(D_SOURCE),"--phase","preflight"])
 run("D_s1_attention_and_kv_replay",[sys.executable,str(D_KV),"--resume"],attempts=3)
 status=read(D_OUT/"S1_kv_error_replay_validation.json")
 if status.get("status")!="complete" or status.get("scenario_count")!=9:raise RuntimeError(f"S1-specific K/V replay incomplete: {status}")
 replay=read(D_OUT/"replay_validation.json")
 if replay.get("action_token_exact_fraction")!=1.0:raise RuntimeError(f"S1 saved replay action parity failed: {replay}")
 if replay.get("saved_attention_selection_exact_fraction")!=1.0:raise RuntimeError(f"S1 attention selector parity failed: {replay}")
 run("D_budget_matched_offline_analysis",[sys.executable,str(D_SOURCE),"--phase","analyze"])
 atomic(STATUS,{"status":"offline_complete_candidate_review","stage":"D_offline_complete","worker_pid":os.getpid(),"updated_unix":time.time(),"S1_kv_replay":status,"replay_validation":replay,"analysis":read(D_OUT/"offline_analysis_summary.json"),"next":"D1/D2 candidates require offline development evidence review before any scenario rollouts","log_path":str(LOG)})
 log("D source-aligned replay and budget-matched analysis complete; candidate review recorded")
 return 0

if __name__=="__main__":
 try:raise SystemExit(main())
 except BaseException as exc:
  atomic(STATUS,{"status":"failed_resumable","stage":"phase_d_continuation","error":repr(exc),"worker_pid":os.getpid(),"updated_unix":time.time(),"resume_command":f"python {HERE}","log_path":str(LOG)})
  log(f"FAILED RESUMABLY: {exc!r}");raise
