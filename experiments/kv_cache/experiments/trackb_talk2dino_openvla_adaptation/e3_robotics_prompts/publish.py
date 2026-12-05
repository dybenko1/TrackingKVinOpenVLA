#!/usr/bin/env python3
"""Publish compact source/results from the host after the Docker worker finishes."""
import json,subprocess
from pathlib import Path
WT=Path('/home/oscar/projects/TrackingKVinOpenVLA/openvla/cache/worktrees/trackb-dense-grounding-v2')
PKG=WT/'experiments/kv_cache/experiments/trackb_talk2dino_openvla_adaptation/e3_robotics_prompts'
OUT=WT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts'
BRANCH='thesis/trackb-dense-grounding-v2';REMOTE='git@github.com:dybenko1/TrackingKVinOpenVLA.git'
def git(*args,check=True):return subprocess.run(['git','-C',str(WT),*args],check=check,text=True,capture_output=True)
def main():
 if git('branch','--show-current').stdout.strip()!=BRANCH:raise RuntimeError('Wrong publication branch')
 if git('diff','--cached','--name-only').stdout.strip():raise RuntimeError('Refusing to mix pre-staged changes')
 src=[str(p.relative_to(WT)) for p in PKG.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in {'.py','.sh','.json','.md'}]
 git('add','-f',*src)
 for name in ['EXPERIMENT_REPORT.md','README.md','RUN_STATUS.json','training_configuration.json','template_bank.json','configuration_diff.json','dataset_identity_validation.json','visual_cache_identity_validation.json','training_data_alignment_status.json','historical_benchmark_validation.json','historical90_features_manifest.json','historical90_paired_summary.json','historical90_paired_per_frame.csv','environment_versions.json','text_cache_manifest.json','text_embedding_analysis.json','preflight_validation.json','training_history.csv','checkpoint_selection.json','evaluation_summary.json','threshold_sweep.csv','per_frame_metrics.csv','per_role_metrics.csv','original_vs_robotics_comparison.csv','latency_metrics.json','checkpoint_manifest.json','visual_gallery/README.md','visual_gallery/gallery_manifest.csv']:
  p=OUT/name
  if p.is_file() and p.stat().st_size<100_000_000:git('add','-f',str(p.relative_to(WT)))
 for p in (OUT/'visual_gallery').glob('*.png'):
  if p.stat().st_size<20_000_000:git('add','-f',str(p.relative_to(WT)))
 # RUN_STATUS is finalized on host only after the remote ref is verified.
 if git('diff','--cached','--quiet',check=False).returncode:
  git('-c','commit.gpgsign=false','-c','user.name=Codex Research Automation','-c','user.email=codex-research@users.noreply.github.com','commit','-m','Evaluate robotics-specific E3 prompt adaptation')
 sha=git('rev-parse','HEAD').stdout.strip()
 push=subprocess.run(['git','-C',str(WT),'-c','core.sshCommand=ssh -o BatchMode=yes','push',REMOTE,f'{sha}:refs/heads/{BRANCH}'],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180)
 if push.returncode:raise RuntimeError('git push failed: '+push.stdout[-3000:])
 remote=git('ls-remote',REMOTE,f'refs/heads/{BRANCH}').stdout.split()[0]
 if remote!=sha:raise RuntimeError(f'Remote mismatch: local {sha} remote {remote}')
 status={'state':'complete','stage':'published','publication':{'commit_sha':sha,'remote_sha_verified':remote,'branch':BRANCH,'report_url':f'https://github.com/dybenko1/TrackingKVinOpenVLA/blob/{BRANCH}/experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts/EXPERIMENT_REPORT.md'}}
 # Container is unable to resolve the host-linked .git file; status update is via Docker mount.
 code="import json,os,sys;p=sys.argv[1];d=json.loads(sys.argv[2]);t=p+'.tmp';open(t,'w').write(json.dumps(d,indent=2)+'\\n');os.replace(t,p)"
 subprocess.run(['docker','exec','trackb-v1-coco-object-20261126','python','-c',code,'/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_robotics_prompts/RUN_STATUS.json',json.dumps(status)],check=True,capture_output=True,text=True)
 print(json.dumps(status,indent=2))
if __name__=='__main__':main()
