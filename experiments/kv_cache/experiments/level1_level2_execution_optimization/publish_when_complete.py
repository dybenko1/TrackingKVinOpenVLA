#!/usr/bin/env python3
"""Detached host-side continuation for final reports and GitHub publication.

The model workers run in the validated Docker container. This small supervisor
waits for their durable status files, safely resumes dead phase supervisors a
bounded number of times, generates compact reports in Docker, then commits only
this experiment's source and manifest-indexed compact artifacts.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

WT = Path(__file__).resolve().parents[4]
REPO = Path("/home/oscar/projects/TrackingKVinOpenVLA/openvla")
BRANCH = "thesis/trackb-dense-grounding-v2"
CONTAINER = "trackb-v1-coco-object-20261126"
REL = Path("experiments/kv_cache/outputs/level1_level2_execution_optimization")
OUT = WT / REL
SRC = WT / "experiments/kv_cache/experiments/level1_level2_execution_optimization"
LOG_DIR = SRC / "worker_logs"
LOG = LOG_DIR / "publication_supervisor.log"
PID_FILE = LOG_DIR / "publication_supervisor.pid"
PARENT_STATUS = OUT / "persistent_pipeline_status.json"
C_STATUS = OUT / "C_level2_hidden_state_skipping/RUN_STATUS.json"
D_STATUS = OUT / "phase_d_pipeline_status.json"
D_RUN_STATUS = OUT / "D_temporal_adaptive_execution/RUN_STATUS.json"
DC_STATUS = OUT / "phase_d_candidate_status.json"


def read(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def log(message: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC] {message}\n")
        f.flush()
        os.fsync(f.fileno())


def run(args: list[str], *, check=True, timeout=None, capture=False):
    return subprocess.run(args, check=check, timeout=timeout, text=True,
                          cwd=WT,
                          stdout=subprocess.PIPE if capture else None,
                          stderr=subprocess.STDOUT if capture else None)


def write_container_json(path: Path, value: dict) -> None:
    script = (
        "import json,os,sys; p=sys.argv[1]; d=json.load(sys.stdin); "
        "tmp=p+'.tmp'; os.makedirs(os.path.dirname(p),exist_ok=True); "
        "f=open(tmp,'w'); json.dump(d,f,indent=2); f.write('\\n'); f.flush(); os.fsync(f.fileno()); f.close(); os.replace(tmp,p)"
    )
    payload = json.dumps(value)
    subprocess.run(["docker", "exec", "-i", CONTAINER, "/opt/venv/bin/python", "-c", script, str(path)],
                   input=payload, text=True, check=True, timeout=30)


def docker_running_python(script_name: str) -> bool:
    needle = f"experiments/kv_cache/experiments/level1_level2_execution_optimization/{script_name}"
    code = """import glob, os, sys
n = sys.argv[1]
me = os.getpid()
found = False
for p in glob.glob('/proc/[0-9]*/cmdline'):
    try:
        pid = int(p.split('/')[2])
        comm = open('/proc/%d/comm' % pid).read().strip()
        args = open(p, 'rb').read().replace(b'\\0', b' ').decode(errors='ignore')
    except Exception:
        continue
    if pid != me and comm.startswith('python') and n in args:
        found = True
        break
print('1' if found else '0')"""
    result = run(["docker", "exec", CONTAINER, "/opt/venv/bin/python", "-c", code, needle],
                 check=False, timeout=30, capture=True)
    return result.returncode == 0 and result.stdout.strip() == "1"


def docker_detach(script: str, log_name: str) -> None:
    cmd = (
        "cd /opt/openvla/cache/worktrees/trackb-dense-grounding-v2 && "
        "mkdir -p experiments/kv_cache/outputs/level1_level2_execution_optimization/logs && "
        f"nohup /opt/venv/bin/python -u experiments/kv_cache/experiments/level1_level2_execution_optimization/{script} "
        f">> experiments/kv_cache/outputs/level1_level2_execution_optimization/logs/{log_name} 2>&1 </dev/null &"
    )
    run(["docker", "exec", "-d", CONTAINER, "sh", "-lc", cmd], timeout=30)
    log(f"Started detached {script} in {CONTAINER}")


def completed() -> bool:
    c = read(C_STATUS)
    d = read(D_STATUS)
    dr = read(D_RUN_STATUS)
    dc = read(DC_STATUS)
    d_offline = (d.get("status") in {"offline_complete_candidate_review", "complete"}
                 or dr.get("status") in {"offline_complete_no_candidates", "complete"})
    d_candidates = dc.get("status") in {"complete", "complete_no_candidates"}
    return (c.get("status") == "complete" and int(c.get("completed_episodes", 0)) == 18
            and d_offline and d_candidates)


def supervise() -> None:
    PID_FILE.write_text(f"{os.getpid()}\n")
    parent_restarts = d_restarts = candidate_restarts = 0
    log(f"Publication supervisor started; worktree={WT}; branch={BRANCH}; pid={os.getpid()}")
    while not completed():
        c = read(C_STATUS)
        parent = read(PARENT_STATUS)
        d = read(D_STATUS)
        dr = read(D_RUN_STATUS)
        dc = read(DC_STATUS)

        # The primary supervisor has a two-attempt bounded retry. If it exits
        # resumably, restart it from durable episode checkpoints, up to three
        # further times; it skips already completed A/B stages automatically.
        if c.get("status") in {"failed", "failed_resumable"} and not docker_running_python("persistent_pipeline.py"):
            if parent_restarts >= 3:
                log(f"C retry ceiling reached; preserving resumable state: C={c}, parent={parent}")
                time.sleep(300)
                continue
            parent_restarts += 1
            log(f"Restarting primary supervisor from saved C episodes ({parent_restarts}/3); status={c}")
            docker_detach("persistent_pipeline.py", "persistent_pipeline.log")

        # Once C finishes, the source-aligned D replay/analysis worker is
        # independent and can be restarted without rerunning completed episodes.
        if c.get("status") == "complete" and d.get("status") in {"failed", "failed_resumable", "blocked_resumable"}:
            if d_restarts < 5 and not docker_running_python("phase_d_continuation.py"):
                d_restarts += 1
                log(f"Restarting Phase D offline continuation ({d_restarts}/5); status={d}")
                docker_detach("phase_d_continuation.py", "phase_d_continuation.log")

        offline_done = (dr.get("status") in {"offline_analysis_complete", "offline_complete_no_candidates", "complete"}
                        or d.get("status") in {"offline_complete_candidate_review", "complete"})
        if c.get("status") == "complete" and offline_done and dc.get("status") in {"failed", "failed_resumable", "blocked_resumable"}:
            if candidate_restarts < 5 and not docker_running_python("phase_d_candidate_continuation.py"):
                candidate_restarts += 1
                log(f"Restarting D candidate gate from offline evidence ({candidate_restarts}/5); status={dc}")
                docker_detach("phase_d_candidate_continuation.py", "phase_d_candidates.log")

        if int(time.time()) % 300 < 10:
            log(f"Waiting on durable phase completion; C={c.get('status')} {c.get('completed_episodes',0)}/18; "
                f"D={d.get('status') or dr.get('status')}; D-candidates={dc.get('status')}")
        time.sleep(30)

    log("All A-D prerequisite statuses are complete; generating the final compact reports.")
    cmd = ["docker", "exec", CONTAINER, "sh", "-lc",
           "cd /opt/openvla/cache/worktrees/trackb-dense-grounding-v2 && "
           "/opt/venv/bin/python -u experiments/kv_cache/experiments/level1_level2_execution_optimization/generate_reports.py --phases A,B,C,D"]
    report = run(cmd, timeout=180, capture=True)
    log("Report generator output: " + (report.stdout or "").strip().replace("\n", " | "))
    root_status = read(OUT / "RUN_STATUS.json")
    if root_status.get("status") != "complete":
        raise RuntimeError(f"Final report generator did not mark the experiment complete: {root_status}")

    manifest = read(OUT / "artifact_manifest.json")
    publish = [WT / REL / row["path"] for row in manifest.get("files", [])]
    publish.append(OUT / "artifact_manifest.json")
    # Only include source/config/test files from this experiment directory;
    # leave unrelated dirty or untracked files untouched.
    for path in sorted(SRC.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or "worker_logs" in path.parts:
            continue
        if path.suffix in {".py", ".json", ".md"}:
            publish.append(path)
    relpaths = sorted({p.relative_to(WT).as_posix() for p in publish if p.is_file()})
    if not relpaths:
        raise RuntimeError("No publishable source or compact result artifacts found")
    # Final safety: refuse to stage raw episode arrays, logs or model caches.
    forbidden = ("/episodes/", "/partial/", "/interrupted/", "/logs/", "/replay/", "/s1_kv_replay/")
    if any(any(x in f"/{p}" for x in forbidden) for p in relpaths):
        raise RuntimeError("Publish manifest unexpectedly references raw or large files")
    preexisting = run(["git", "diff", "--cached", "--name-only"], timeout=30, capture=True).stdout.splitlines()
    if preexisting:
        raise RuntimeError(f"Refusing to commit pre-staged files from another task: {preexisting}")
    run(["git", "add", "-f", "--", *relpaths], timeout=120)
    staged = run(["git", "diff", "--cached", "--name-only"], timeout=30, capture=True).stdout.splitlines()
    if set(staged) != set(relpaths):
        raise RuntimeError(f"Unexpected staged paths; expected {len(relpaths)}, got {len(staged)}")
    run(["git", "-c", "user.name=Dybenko", "-c", "user.email=5200749+dybenko1@users.noreply.github.com",
         "commit", "-m", "Complete OpenVLA KV execution optimization experiment"], timeout=180)
    commit = run(["git", "rev-parse", "HEAD"], capture=True).stdout.strip()
    log(f"Created local experiment commit {commit}; pushing from the main clone to GitHub.")

    # Worktree and main clone share their git directory/refs. Push that branch
    # to GitHub from the main clone, then verify independently with ls-remote.
    # Network/DNS failures
    # leave a valid local commit and are retried without repeating experiments.
    push_attempt = 0
    while push_attempt < 24:
        push_attempt += 1
        remote = run(["git", "-C", str(REPO), "push", "origin", BRANCH], check=False,
                     timeout=180, capture=True)
        verify = run(["git", "-C", str(REPO), "ls-remote", "origin", f"refs/heads/{BRANCH}"],
                     check=False, timeout=60, capture=True)
        remote_sha = (verify.stdout or "").split()[0] if verify.returncode == 0 and verify.stdout.strip() else ""
        if remote.returncode == 0 and remote_sha == commit:
            log(f"GitHub push verified at {commit}")
            status_path = OUT / "publication_status.json"
            write_container_json(status_path,{"status":"verified","commit":commit,
                "remote_branch":BRANCH,"remote_sha":remote_sha,"updated_unix":time.time()})
            return
        detail = (remote.stdout or "") + "\n" + (verify.stdout or "")
        log(f"GitHub publication attempt {push_attempt}/24 failed (push={remote.returncode}, verify={verify.returncode}): {detail.strip()}")
        time.sleep(600)
    status_path = OUT / "publication_status.json"
    write_container_json(status_path,{"status":"local_commit_remote_unverified","commit":commit,
        "remote_branch":BRANCH,"last_error":"GitHub DNS/network or authentication unavailable; see worker log.",
        "updated_unix":time.time()})
    log(f"Push retry budget exhausted; local commit {commit} preserved, remote verification pending.")


if __name__ == "__main__":
    try:
        supervise()
    except BaseException as exc:
        log(f"Publication supervisor failed: {exc!r}")
        raise
