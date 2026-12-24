#!/usr/bin/env python3
"""Validate the frozen KEEP-A scenario selection and create a balanced run order."""
import argparse, hashlib, json, random
from collections import defaultdict
from pathlib import Path

SUITES=("libero_spatial","libero_object","libero_goal","libero_10")

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--manifest",type=Path,required=True); ap.add_argument("--out",type=Path,required=True); a=ap.parse_args()
    d=json.loads(a.manifest.read_text()); rows=d["scenarios"]
    keys=[(x["suite"],int(x["task_id"]),int(x["initial_state_id"])) for x in rows]
    if len(keys)!=36 or len(set(keys))!=36: raise SystemExit("manifest must contain exactly 36 unique scenarios")
    groups=defaultdict(list)
    for x in rows:
        if int(x["seed"])!=7 or int(x["settling_steps"])!=10: raise SystemExit("seed/settling mismatch")
        groups[(x["suite"],int(x["task_id"]))].append(x)
    if set(s for s,_,_ in keys)!=set(SUITES): raise SystemExit("four-suite set mismatch")
    if len(groups)!=12 or any(len(v)!=3 for v in groups.values()): raise SystemExit("expected 3 tasks/suite and 3 states/task")
    if any(len({int(x["initial_state_id"]) for x in v})!=3 for v in groups.values()): raise SystemExit("duplicate initial state in task cluster")
    runs=[]; run_index=0
    # Alternate arm-first order by suite/task cluster. Each call keeps a task's
    # three matched states together, so the same checkpoint/model can stay loaded.
    for si,suite in enumerate(SUITES):
        tasks=sorted(t for s,t in groups if s==suite)
        for ti,task in enumerate(tasks):
            states=sorted(int(x["initial_state_id"]) for x in groups[(suite,task)])
            arms=("V2-E3-Gripper","KEEP-B50") if (si+ti)%2==0 else ("KEEP-B50","V2-E3-Gripper")
            for arm in arms:
                run_index+=1
                runs.append({"run_index":run_index,"suite":suite,"task_id":task,"arm":arm,
                             "scenarios":[f"{task}:{state}" for state in states],"matched_partner":arms[1] if arm==arms[0] else arms[0]})
    payload={"experiment_id":"KEEP-B-01","scenarios_sha256":hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
             "scenario_count":36,"episodes_per_arm":36,"total_episodes":72,"runs":runs,
             "run_order":"Within each suite/task cluster, run both arms over the same three states; alternate which arm runs first across task clusters and suites.",
             "gpu_serial":True}
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps({"scenarios":36,"runs":len(runs),"episodes":72,"order_sha256":hashlib.sha256(a.out.read_bytes()).hexdigest()},indent=2))
if __name__=="__main__": main()
