"""Publish a completed audit and verify the exact remote branch revision."""
import json
import os
from pathlib import Path
import subprocess
import time

from publish import WORKTREE, PKG, OUT, BRANCH, REMOTE, REPORT, git

SMALL = ('README.md','EXPERIMENT_REPORT.md','annotation_validation.json','feature_drift_metrics.csv',
         'historical_benchmark_metrics.csv','previous_holdout_metrics.csv','demonstration_holdout_metrics.csv',
         'consolidated_evaluation_metrics.csv','failure_analysis.csv','failure_analysis_report.md',
         'object_size_stratified_metrics.csv','conservative_threshold_sweep.csv','role_specific_threshold_sweep.csv',
         'calibration_comparison.json','integrated_latency_metrics.json','policy_parity_validation.json',
         'historical_threshold_provenance.json','historical_benchmark_per_frame.csv','previous_holdout_per_frame.csv',
         'legacy_role_diagnostics.csv','legacy_task_demo_metrics.csv','expanded_task_demo_metrics.csv',
         'worst_observations.csv','runtime_query_visibility_sensitivity.csv','completion_validation.json',
         'contact_validation.json','figures/threshold_calibration.png','dataset_manifest_public.json','test_task_manifest.json',
         'ROLE_AND_CHECKPOINT_AUDIT.md','role_protection_audit.csv','checkpoint_selection_audit.json',
         'checkpoint_selection_development.csv','matched_operating_points_audit.csv','audited_checkpoint_legacy_metrics.csv',
         'summary.json','role_metrics.csv')
CONTAINER='trackb-v1-coco-object-20261126'
REF=f'refs/heads/{BRANCH}'
REPO_URL='https://github.com/dybenko1/TrackingKVinOpenVLA'


def verified_push():
    head=git('rev-parse','HEAD').stdout.strip()
    subprocess.run(['git','-C',str(WORKTREE),'push',REMOTE,f'{head}:{REF}'],check=True,timeout=120)
    observed=subprocess.run(['git','-C',str(WORKTREE),'ls-remote',REMOTE,REF],
                            check=True,text=True,capture_output=True,timeout=30).stdout.split()
    if not observed or observed[0]!=head:raise RuntimeError(f'Remote revision mismatch: {observed!r} expected {head}')
    return head


def commit(message):
    if git('diff','--cached','--quiet',check=False).returncode==1:
        git('-c','commit.gpgsign=false','commit','-m',message)


def main():
    os.environ['GIT_SSH_COMMAND']='ssh -o BatchMode=yes -o ConnectTimeout=10'
    if git('branch','--show-current').stdout.strip()!=BRANCH:raise RuntimeError('Wrong publication branch')
    if git('diff','--cached','--name-only').stdout.strip():raise RuntimeError('Unrelated files are staged')
    status_path=OUT/'COMPLETION_STATUS.json'
    for _ in range(180):
        s=json.loads(status_path.read_text())
        if s['state']=='complete_pending_publication':break
        if s['state']=='failed':raise RuntimeError(f"Completion worker failed at {s['stage']}. See {s['log']}")
        time.sleep(10)
    else:raise TimeoutError('Worker did not become publication-ready')
    gallery=OUT/'visual_evaluation'
    sources=sorted(PKG.glob('completion_*.py'))+[PKG/'run_completion.sh',PKG/'run_role_amendment.sh',PKG/'publish_completion.py',PKG/'prepare.py']
    compact=[OUT/x for x in SMALL]+[gallery/'README.md',gallery/'gallery_manifest.csv',gallery/'gallery_version.json',
                                    gallery/'partial_protection.md',gallery/'partial_protection_manifest.csv']
    compact.extend(sorted((gallery/'figures').rglob('*.png')))
    for f in (*sources,*compact):
        if not f.is_file() or f.stat().st_size>=20_000_000:
            raise ValueError(f'Missing or oversized upload: {f}')
    git('add','-f',*(str(f.relative_to(WORKTREE)) for f in (*sources,*compact)))
    commit('Complete E3 holdout, failure, calibration and integrated runtime audit')
    content_sha=verified_push()
    result=dict(state='complete',stage='published',publication=dict(branch=BRANCH,
            verified_content_commit=content_sha,report_url=f'{REPO_URL}/blob/{content_sha}/{REPORT}'),
            checkpoint_epoch=26,scope='Frozen post-training E3 completion audit. See the report for protocol limitations.')
    write="import json,sys;from pathlib import Path;p=Path(sys.argv[1]);t=p.with_suffix('.tmp');t.write_text(json.dumps(json.loads(sys.argv[2]),indent=2)+'\\n');t.replace(p)"
    container_out=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')/OUT.relative_to(WORKTREE)
    subprocess.run(['docker','exec',CONTAINER,'python','-c',write,str(container_out/'RUN_STATUS.json'),json.dumps(result)],
                   check=True,timeout=20)
    git('add','-f',str((OUT/'RUN_STATUS.json').relative_to(WORKTREE)))
    commit('Record verified E3 completion publication')
    final_sha=verified_push()
    print(json.dumps(dict(commit_sha=final_sha,content_sha=content_sha,report_url=result['publication']['report_url']),indent=2))


if __name__=='__main__':main()
