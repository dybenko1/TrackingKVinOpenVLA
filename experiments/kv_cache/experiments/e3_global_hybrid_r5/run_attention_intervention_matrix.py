#!/usr/bin/env python3
"""Run step-2 C0/C1/C2 and count-matched random controls on frozen inputs."""
import json,subprocess,sys,time
from pathlib import Path
ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis'
SCRIPT=ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5/rolling_reference_smoke.py'
cases=[(t,s,tau) for tau in ('0.475','0.500') for t,s in ((4,0),(4,1),(4,2),(7,2),(7,0),(5,2))]
OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(parents=True,exist_ok=True)
log=OUT/'logs'/f'attention_interventions_{time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())}.log'
status=OUT/'attention_interventions_status.json'
def save(state,n,active=None,error=None):
    tmp=status.with_suffix('.json.tmp');tmp.write_text(json.dumps({'stage':'C_single_decision_interventions','status':state,
        'completed':n,'total':len(cases),'active':active,'error':error,'log':str(log),'updated_unix':time.time()},indent=2)+'\n');tmp.replace(status)
done=0
with log.open('a',buffering=1) as f:
    for tid,sid,tau in cases:
        label=f'task{tid}/state{sid}/tau{tau}'
        result=OUT/f'attention_interventions/task{tid}_state{sid}/tau_{tau.replace(".","p")}/results.json'
        if result.exists() and json.loads(result.read_text()).get('status')=='complete':
            done+=1;save('running',done,label);f.write(f'[skip] {label} already complete\n');continue
        save('running',done,label);f.write(f'[start] {label} {time.strftime("%FT%TZ",time.gmtime())}\n')
        cmd=[sys.executable,'-u',str(SCRIPT),'--task-id',str(tid),'--state-id',str(sid),'--threshold',tau,'--attention-interventions']
        r=subprocess.run(cmd,cwd=str(ROOT),stdout=f,stderr=subprocess.STDOUT)
        if r.returncode:
            save('failed',done,label,f'exit_code={r.returncode}');raise SystemExit(r.returncode)
        done+=1;save('running',done,label);f.write(f'[complete] {label}\n')
save('complete',done)
