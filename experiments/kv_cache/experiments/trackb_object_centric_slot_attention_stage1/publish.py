from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

WORKTREE=Path(os.environ.get("SLOT_STAGE1_WORKTREE", "/opt/openvla/cache/worktrees/trackb-dense-grounding-v2"))
OUT=WORKTREE/"experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1"
REMOTE="git@github.com:dybenko1/TrackingKVinOpenVLA.git"
BRANCH="thesis/trackb-dense-grounding-v2"


def git(*args,check=True):
    return subprocess.run(["git","-C",str(WORKTREE),*args],check=check,text=True,capture_output=True)


def publish(status_only=False):
    branch=git("branch","--show-current").stdout.strip()
    if branch!=BRANCH:raise RuntimeError(f"Refusing publication from {branch}")
    staged=git("diff","--cached","--name-only").stdout.strip()
    if staged:raise RuntimeError(f"Refusing to mix pre-staged user files into publication: {staged}")
    if status_only:
        git("add","-f","experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1/RUN_STATUS.json")
    else:
        source="experiments/kv_cache/experiments/trackb_object_centric_slot_attention_stage1"
        # Stage source/configuration files explicitly; `git add -f <dir>` also
        # picks up ignored runtime `__pycache__` bytecode created by the worker.
        source_files=[str(p.relative_to(WORKTREE)) for p in (WORKTREE/source).rglob("*")
                      if p.is_file() and "__pycache__" not in p.parts
                      and p.suffix in {".py",".sh",".json",".md"}]
        if source_files:git("add","-f",*source_files)
        names=["README.md","EXPERIMENT_REPORT.md","RUN_STATUS.json","configuration.json","architecture.md",
               "bridge_dataset_manifest.json","libero_dataset_manifest.json","feature_cache_validation.json",
               "training_history.csv","development_metrics.csv","object_discovery_metrics.json",
               "oracle_slot_selection_metrics.json","development_object_discovery_metrics.csv",
               "heldout_object_discovery_metrics.csv","object_discovery_metrics.csv","development_per_role_metrics.csv","heldout_per_role_metrics.csv","per_role_metrics.csv",
               "policy_parity_validation.json","latency_metrics.json","smoke_validation.json","summary.json",
               "best_development_masks.npz"]
        for name in names:
            path=OUT/name
            if path.is_file():git("add","-f",str(path.relative_to(WORKTREE)))
        figs=OUT/"figures"
        if figs.exists():git("add","-f",str(figs.relative_to(WORKTREE)))
        audit=OUT/"visual_segmentation_audit"
        if audit.exists():git("add","-f",str(audit.relative_to(WORKTREE)))
    diff=git("diff","--cached","--stat").stdout
    if not git("diff","--cached","--quiet",check=False).returncode:
        return {"status":"no_changes_to_publish","diff":diff}
    message="Add OpenVLA DINOv2 object-centric Slot Attention Stage 1 results" if not status_only else "Record verified Slot Attention Stage 1 publication status"
    git("-c","commit.gpgsign=false","commit","-m",message)
    commit=git("rev-parse","HEAD").stdout.strip()
    push=subprocess.run(["git","-C",str(WORKTREE),"-c","core.sshCommand=ssh -o BatchMode=yes","push",REMOTE,f"HEAD:refs/heads/{BRANCH}"],text=True,capture_output=True)
    if push.returncode:
        raise RuntimeError(f"GitHub push failed: {push.stderr.strip()} {push.stdout.strip()}")
    remote=git("ls-remote",REMOTE,f"refs/heads/{BRANCH}").stdout.strip().split()
    if not remote or remote[0]!=commit:raise RuntimeError(f"Remote ref verification failed: local={commit}, remote={remote}")
    result={"status":"published_and_remote_sha_verified","commit_sha":commit,"remote_sha":remote[0],
            "branch":BRANCH,"report_url":f"https://github.com/dybenko1/TrackingKVinOpenVLA/blob/{commit}/experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1/EXPERIMENT_REPORT.md",
            "diff":diff}
    if not status_only:
        status_path=OUT/"RUN_STATUS.json"
        try: status=json.loads(status_path.read_text())
        except Exception: status={}
        status.update({"state":"complete","stage":"published","publication":{
            "payload_commit_sha":commit,"payload_remote_sha_verified":remote[0],"branch":BRANCH,
            "report_url":result["report_url"]},"resume_command":None})
        temp=status_path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(status,indent=2,sort_keys=True)+"\n");os.replace(temp,status_path)
        # Publish the terminal status separately. The status records the
        # already-verified payload commit; the final commit is independently
        # verified by ls-remote and returned to the caller.
        return {**result,"status_commit_pending":True}
    return result


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--status-only",action="store_true")
    args=parser.parse_args()
    print(json.dumps(publish(status_only=args.status_only),indent=2))
