#!/usr/bin/env python3
"""Sequential, restartable four-arm V2-WITH-TEXT-01 campaign supervisor."""
from __future__ import annotations
import datetime as dt, json, os, signal, subprocess, sys, time
from pathlib import Path

ROOT=Path(os.environ.get("V2_TEXT_ROOT","/opt/openvla/cache/worktrees/trackb-v2-with-text-01"))
OUT=ROOT/"experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_with_text_01"
SRC=ROOT/"experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_with_text_01"
PLAN=OUT/"campaign_plan.json"; CHECKPOINT_MAP=OUT/"checkpoint_map.json"; DIAG=OUT/"diagnostic_manifest.json"
RUNS=OUT/"closed_loop"; LOGS=OUT/"worker_logs"; STATUS=OUT/"RUN_STATUS.json"; HISTORY=OUT/"RUN_HISTORY.jsonl"
PY=Path("/opt/venv/bin/python")
stopping=False

def now(): return dt.datetime.now(dt.timezone.utc).isoformat()
def atomic_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w") as f: json.dump(obj,f,indent=2,sort_keys=True); f.write("\n"); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)
def append_event(obj):
    HISTORY.parent.mkdir(parents=True,exist_ok=True)
    with HISTORY.open("a") as f: f.write(json.dumps({"timestamp_utc":now(),**obj},sort_keys=True)+"\n"); f.flush(); os.fsync(f.fileno())
def completed_ledger():
    out=[]
    for path in RUNS.glob("*/V2-*/episodes/*.json"):
        try:
            d=json.loads(path.read_text())
            if d.get("episode_status")=="complete": out.append((d.get("suite"),d.get("arm"),int(d.get("task_id")),int(d.get("initial_state_id"))))
        except Exception: pass
    return out
def update(state,stage,detail=None,group=None,attempt=None):
    ledger=completed_ledger()
    d={"experiment_id":"V2-WITH-TEXT-01","state":state,"stage":stage,"detail":detail,
      "planned_episodes":144,"completed_episodes":len(set(ledger)),"completed_groups":sorted(_completed_groups),
      "active_group":group,"active_attempt":attempt,"worker_pid":os.getpid(),"host":os.uname().nodename,
      "updated_at_utc":now(),"output_root":str(OUT),"resume_command":"python campaign_supervisor.py"}
    atomic_json(STATUS,d)

def on_signal(signum,frame):
    global stopping; stopping=True
for sig in (signal.SIGTERM,signal.SIGINT): signal.signal(sig,on_signal)

def main():
    global _completed_groups
    if not PLAN.exists() or not CHECKPOINT_MAP.exists() or not DIAG.exists(): raise RuntimeError("Frozen campaign/diagnostic/checkpoint manifests missing")
    plan=json.loads(PLAN.read_text()); groups=plan["groups"]
    if len(groups)!=16 or plan.get("planned_closed_loop_episodes")!=144: raise RuntimeError("Campaign plan is not the frozen 16x9 / 144-episode design")
    _completed_groups=set()
    LOGS.mkdir(parents=True,exist_ok=True); RUNS.mkdir(parents=True,exist_ok=True)
    update("running","preflight","checking GPU/container runtime and frozen checkpoint paths")
    ck=json.loads(CHECKPOINT_MAP.read_text())
    for suite,path in ck.items():
        if not Path(path).exists(): raise RuntimeError(f"Checkpoint unavailable for {suite}: {path}")
    import torch
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable in campaign container")
    device=torch.cuda.get_device_name(0)
    if "Orin" not in device and "Jetson" not in device: raise RuntimeError(f"Unexpected campaign GPU {device}")
    append_event({"state":"running","stage":"preflight_passed","gpu":device,"groups":len(groups),"planned_episodes":144})
    for index,g in enumerate(groups):
        if stopping: break
        group=g["group_id"]
        expected={(g["suite"],g["arm"],int(s["task_id"]),int(s["initial_state_id"])) for s in g["scenarios"]}
        done=set(completed_ledger())
        if expected.issubset(done):
            _completed_groups.add(group); update("running","resume_skip_completed_group",group=group); continue
        args=[str(PY),"-u",str(SRC/"text_runner.py"),"--suite",g["suite"],"--arm",g["arm"],
            "--checkpoint-map",str(CHECKPOINT_MAP),"--output",str(RUNS),"--diagnostic-manifest",str(DIAG),
            "--seed","7","--settling-steps","10"]
        for s in g["scenarios"]: args += ["--scenario",f'{int(s["task_id"])}:{int(s["initial_state_id"])}']
        last_rc=None
        for attempt in range(1,4):
            if stopping: break
            log=LOGS/f"{index+1:02d}_{group}_attempt{attempt}.log"
            update("running","episode_group",f"{index+1}/16 {group}",group,attempt)
            append_event({"state":"running","stage":"group_start","group":group,"attempt":attempt,"command":args,"log":str(log)})
            with log.open("ab",buffering=0) as stream:
                proc=subprocess.Popen(args,cwd=ROOT,env=os.environ.copy(),stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                while proc.poll() is None:
                    if stopping:
                        proc.terminate()
                    update("running","episode_group",f"{index+1}/16 {group}; completed {len(set(completed_ledger()))}/144",group,attempt)
                    time.sleep(30)
                last_rc=proc.returncode
            append_event({"state":"group_exit","group":group,"attempt":attempt,"returncode":last_rc,"completed_episodes":len(set(completed_ledger()))})
            if last_rc==0:
                break
            if attempt<3 and not stopping: time.sleep(30*attempt)
        if stopping:
            update("paused","signal_received","safe stop after child terminated",group)
            append_event({"state":"paused","stage":"signal_received","group":group}); return 143
        if last_rc!=0:
            update("failed","episode_group",f"group {group} failed after 3 attempts, rc={last_rc}",group)
            append_event({"state":"failed","stage":"episode_group","group":group,"returncode":last_rc}); return 1
        _completed_groups.add(group)
        expected={(g["suite"],g["arm"],int(s["task_id"]),int(s["initial_state_id"])) for s in g["scenarios"]}
        if not expected.issubset(set(completed_ledger())):
            raise RuntimeError(f"Runner returned success without all 9 complete episode records for {group}")
        update("running","group_complete",f"{index+1}/16 {group}",group)
        append_event({"state":"running","stage":"group_complete","group":group,"completed_episodes":len(set(completed_ledger()))})
    n=len(set(completed_ledger()))
    if stopping:
        update("paused","signal_received",f"safe stop with {n}/144 complete")
        return 143
    if n!=144:
        update("failed","ledger_check",f"only {n}/144 complete after all groups")
        return 2
    update("running","analysis","144 episode records verified; generating paired metrics, reports, figures, and artifact checksums")
    analysis_log=LOGS/"analysis.log"
    with analysis_log.open("ab",buffering=0) as stream:
        rc=subprocess.run([str(PY),str(SRC/"analyze_results.py")],cwd=ROOT,env=os.environ.copy(),stdout=stream,stderr=subprocess.STDOUT).returncode
    if rc!=0:
        update("failed","analysis",f"analysis script returned {rc}")
        append_event({"state":"failed","stage":"analysis","returncode":rc});return rc
    append_event({"state":"running","stage":"analysis_complete","report":str(OUT/"V2_WITH_TEXT_01_MASTER_REPORT.md")})
    publish=SRC/"publish_results.sh"
    pub_log=LOGS/"publication.log"
    with pub_log.open("ab",buffering=0) as stream:
        rc=subprocess.run(["bash",str(publish)],cwd=ROOT,env=os.environ.copy(),stdout=stream,stderr=subprocess.STDOUT).returncode
    if rc!=0:
        update("publication_pending","git_publication",f"analysis complete; publication command returned {rc}")
        append_event({"state":"publication_pending","stage":"git_publication","returncode":rc,"report":str(OUT/"V2_WITH_TEXT_01_MASTER_REPORT.md")})
        return rc
    update("complete","published","144 episodes analyzed; local commit and remote verification completed")
    append_event({"state":"complete","stage":"published","completed_episodes":144})
    return 0

if __name__=="__main__":
    try: rc=main()
    except Exception as exc:
        try:
            update("failed","supervisor_exception",repr(exc))
            append_event({"state":"failed","stage":"supervisor_exception","error":repr(exc)})
        except Exception: pass
        raise
    raise SystemExit(rc)
