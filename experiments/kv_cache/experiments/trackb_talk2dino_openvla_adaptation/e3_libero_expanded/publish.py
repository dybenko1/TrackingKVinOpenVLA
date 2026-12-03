#!/usr/bin/env python3
"""Host-side publication of only E3 source and compact results."""
import json, os, subprocess, sys
from pathlib import Path
WORKTREE=Path('/home/oscar/projects/TrackingKVinOpenVLA/openvla/cache/worktrees/trackb-dense-grounding-v2')
PKG=WORKTREE/'experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_libero_expanded'
OUT=WORKTREE/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded'
BRANCH='thesis/trackb-dense-grounding-v2';REMOTE='git@github.com:dybenko1/TrackingKVinOpenVLA.git'
REPORT='experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded/EXPERIMENT_REPORT.md'
def git(*args,check=True): return subprocess.run(['git','-C',str(WORKTREE),*args],text=True,capture_output=True,check=check)
def publish():
 if git('branch','--show-current').stdout.strip()!=BRANCH:raise RuntimeError('Refusing to publish from unexpected branch')
 if git('diff','--cached','--name-only').stdout.strip():raise RuntimeError('Refusing to mix pre-staged changes')
 files=[str(p.relative_to(WORKTREE)) for p in PKG.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in {'.py','.sh','.json','.md'}]
 if files:git('add','-f',*files)
 # Only compact, reproducible outputs; never stage feature arrays, images or checkpoints.
 names=('README.md','EXPERIMENT_REPORT.md','RUN_STATUS.json','configuration.json','architecture.md','loss_specification.md','dataset_manifest_public.json','dataset_split_audit.json','annotation_validation.json','feature_cache_validation.json','epoch_zero_metrics.json','training_summary.json','initialization_diagnostics.json','model_initialization.json','pixel_union_audit.json','test_task_manifest.json','training_history.csv','development_metrics.csv','threshold_sweep.csv','summary.json','per_frame_metrics.csv','role_metrics.csv','policy_parity_validation.json','latency_metrics.json','smoke_validation.json')
 for name in (*names,'paired_task_demo_metrics.csv','figures/training_and_development.png'):
  p=OUT/name
  if p.is_file() and p.stat().st_size < 20_000_000:git('add','-f',str(p.relative_to(WORKTREE)))
 if git('diff','--cached','--quiet',check=False).returncode:
  git('-c','commit.gpgsign=false','commit','-m','Add LIBERO-specific Talk2DINO block-24 adaptation results')
 sha=git('rev-parse','HEAD').stdout.strip()
 push=subprocess.run(['git','-C',str(WORKTREE),'-c','core.sshCommand=ssh -o BatchMode=yes','push',REMOTE,f'{sha}:refs/heads/{BRANCH}'],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
 if push.returncode:raise RuntimeError('GitHub push failed: '+push.stdout[-3000:])
 remote=git('ls-remote',REMOTE,f'refs/heads/{BRANCH}')
 actual=remote.stdout.split()[0] if remote.stdout.strip() else ''
 if actual!=sha:raise RuntimeError(f'Remote ref verification mismatch local={sha} remote={actual}')
 status={'state':'complete','stage':'published','publication':{'commit_sha':sha,'remote_sha_verified':actual,'branch':BRANCH,'report_url':f'https://github.com/dybenko1/TrackingKVinOpenVLA/blob/{BRANCH}/{REPORT}'}}
 # The Docker worker owns the output directory; update status via its root
 # process rather than changing shared-directory permissions.
 code="import json,os,sys;p=sys.argv[1];d=json.loads(sys.argv[2]);t=p+'.tmp';open(t,'w').write(json.dumps(d,indent=2)+'\\n');os.replace(t,p)"
 subprocess.run(['docker','exec','trackb-v1-coco-object-20261126','python','-c',code,'/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded/RUN_STATUS.json',json.dumps(status)],check=True,text=True,capture_output=True)
 return status
if __name__=='__main__': print(json.dumps(publish(),indent=2))
