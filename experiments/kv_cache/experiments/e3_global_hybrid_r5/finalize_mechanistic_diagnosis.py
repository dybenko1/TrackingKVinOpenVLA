#!/usr/bin/env python3
"""Wait for bounded interventions, regenerate compact reports and checksums."""
import json,subprocess,sys,time
from pathlib import Path
ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis'
SRC=ROOT/'experiments/kv_cache/experiments/e3_global_hybrid_r5'
STATUS=OUT/'diagnostic_finalize_pipeline_status.json';LOG=OUT/'logs/diagnostic_finalize_pipeline.log'

def save(stage,status,**kw):
    p=STATUS.with_suffix('.json.tmp');p.write_text(json.dumps({'stage':stage,'status':status,'updated_unix':time.time(),**kw},indent=2)+'\n');p.replace(STATUS)
def run(script):
    with LOG.open('a',buffering=1) as f:
        f.write(f'\n[{time.strftime("%FT%TZ",time.gmtime())}] START {script}\n')
        r=subprocess.run([sys.executable,'-u',str(SRC/script)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        f.write(f'[{time.strftime("%FT%TZ",time.gmtime())}] END {script} exit={r.returncode}\n')
    return r.returncode

def main():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
    save('wait_for_role_query_interventions','running')
    stage=OUT/'role_query_action_interventions_status.json'
    while True:
        try:d=json.loads(stage.read_text());state=d.get('status')
        except Exception:state=None
        if state in ('complete','failed'):break
        time.sleep(20)
    if state!='complete':save('role_query_action_interventions','failed',detail=d);return 3
    for label,script in [('layerwise_context_interventions','run_layerwise_context_interventions.py'),
                         ('sequential_summary','summarize_sequential_attention.py'),
                         ('base_report_and_metrics','summarize_failure_diagnosis.py'),
                         ('base_figures','plot_failure_diagnosis.py'),
                         ('final_report_addenda_and_checksums','augment_mechanistic_report.py')]:
        save(label,'running')
        code=run(script)
        if code:save(label,'failed',exit_code=code);return code
    save('complete_partial_diagnostic','complete',diagnostic_status='PARTIAL_DIAGNOSTIC',
         report=str(OUT/'DIAGNOSTIC_REPORT.md'),status_json=str(OUT/'RUN_STATUS.json'))
    print(json.dumps(json.loads(STATUS.read_text()),indent=2))
if __name__=='__main__':main()
