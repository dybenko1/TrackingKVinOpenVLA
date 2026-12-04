#!/usr/bin/env python3
"""Resumable closed-loop BG-streak threshold comparison for the five requested points."""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
OUT = REPO / 'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/threshold_sweep'
THRESHOLDS = (0.430, 0.450, 0.475, 0.500, 0.525)

def atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        json.dump(obj, f, indent=2, sort_keys=True); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    status_path = OUT / 'RUN_STATUS.json'
    status = {'status':'running', 'stage':'threshold_sweep', 'thresholds':list(THRESHOLDS),
              'completed_thresholds':[], 'active_threshold':None, 'updated_unix':time.time(),
              'resume_command':f'python {HERE}/run_threshold_sweep.py'}
    for i, tau in enumerate(THRESHOLDS):
        tag = f'threshold_{tau:.3f}'.replace('.', 'p')
        child = OUT / tag
        summary_path = child / 'summary.json'
        if summary_path.is_file():
            try:
                old = json.loads(summary_path.read_text())
                if old.get('status') == 'complete' and abs(float(old.get('threshold', -1))-tau) < 1e-9:
                    status['completed_thresholds'].append(tau)
                    continue
            except Exception:
                pass
        status.update({'status':'running','stage':'closed_loop_evaluation','active_threshold':tau,
                       'threshold_index':i+1,'updated_unix':time.time()})
        atomic_json(status_path, status)
        log = child / 'execution.log'; child.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(HERE/'e3_bg_streak5.py'), '--threshold', f'{tau:.3f}',
               '--output-dir', str(child), '--resume']
        with log.open('a') as f:
            f.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] START threshold={tau:.3f} cmd={' '.join(cmd)}\n")
            f.flush()
            proc = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, check=False)
            f.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] EXIT code={proc.returncode}\n")
        if proc.returncode != 0:
            status.update({'status':'failed','failed_stage':'closed_loop_evaluation','active_threshold':tau,
                           'exit_code':proc.returncode,'updated_unix':time.time(),
                           'error_log':str(log)})
            atomic_json(status_path, status)
            raise SystemExit(proc.returncode)
        status['completed_thresholds'].append(tau)
        status.update({'active_threshold':None,'updated_unix':time.time()})
        atomic_json(status_path, status)
    status.update({'stage':'append_results','active_threshold':None,'updated_unix':time.time()})
    atomic_json(status_path, status)
    subprocess.run([sys.executable, str(HERE/'append_threshold_sweep.py')], cwd=REPO, check=True)
    status.update({'status':'complete','stage':'complete','updated_unix':time.time(),
                   'results':'summary.json','report':'../EXPERIMENT_REPORT.md'})
    atomic_json(status_path, status)
    print(json.dumps(status, indent=2), flush=True)

if __name__ == '__main__': main()
