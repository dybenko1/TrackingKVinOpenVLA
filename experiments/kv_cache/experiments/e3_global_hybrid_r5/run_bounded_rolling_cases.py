#!/usr/bin/env python3
"""Persistent bounded dense-reference checks over selected replay pairs."""
import json, subprocess, sys, time
from pathlib import Path

ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis'
SCRIPT=ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5/rolling_reference_smoke.py'
OUT.mkdir(parents=True,exist_ok=True)
log=OUT/'logs'/f'rolling_cases_{time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())}.log'
log.parent.mkdir(parents=True,exist_ok=True)
cases=[(t,s,tau) for tau in ('0.409','0.475','0.500') for t,s in ((4,0),(4,1),(4,2),(7,2),(7,0),(5,2))]
status=OUT/'rolling_cases_status.json'
def save(state,completed,active=None,error=None):
    tmp=status.with_suffix('.json.tmp')
    tmp.write_text(json.dumps({'stage':'bounded_rolling_cases','status':state,
        'completed':completed,'total':len(cases),'active':active,'error':error,
        'updated_unix':time.time(),'log':str(log)},indent=2)+'\n')
    tmp.replace(status)
done=0
for task,state,tau in cases:
    prior=OUT/f'rolling_cases/task{task}_state{state}/tau_{tau.replace(".","p")}.json'
    if prior.exists():
        try:
            if json.loads(prior.read_text()).get('attention_qk_cross_counterfactuals'):
                done+=1
        except Exception:pass
save('running',done)
with log.open('a',buffering=1) as f:
    for task,state,tau in cases:
        label=f'task{task}/state{state}/tau{tau}'
        prior=OUT/f'rolling_cases/task{task}_state{state}/tau_{tau.replace(".","p")}.json'
        if prior.exists():
            try:
                if json.loads(prior.read_text()).get('attention_qk_cross_counterfactuals'):
                    f.write(f'[skip] {label} already has valid cross-Q/K metrics\n')
                    continue
            except Exception:pass
        i=done+1
        f.write(f'[{i}/{len(cases)}] {label} start {time.strftime("%FT%TZ",time.gmtime())}\n')
        save('running',done,label)
        cmd=[sys.executable,'-u',str(SCRIPT),'--task-id',str(task),'--state-id',str(state),'--threshold',tau]
        r=subprocess.run(cmd,cwd=str(ROOT),stdout=f,stderr=subprocess.STDOUT)
        if r.returncode:
            save('failed',i-1,label,f'exit_code={r.returncode}')
            raise SystemExit(r.returncode)
        done+=1
        save('running',done,label)
        f.write(f'[{i}/{len(cases)}] {label} complete {time.strftime("%FT%TZ",time.gmtime())}\n')
save('complete',len(cases))
