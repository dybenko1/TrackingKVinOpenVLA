"""Report the completion audit from validated machine-readable artifacts."""
from collections import Counter
import csv
import json
from pathlib import Path
import re

import train
import write_report
from completion_legacy_detail import update_legacy
from completion_contacts import main as audit_recorded_contacts
from completion_subgroups import main as evaluate_subgroups
from completion_validation import main as validate_artifacts
from completion_visuals import main as render_comparisons
from completion_metrics import Targets
import numpy as np

OUT=train.OUT


def rows(name):
    with (OUT/name).open() as stream:return list(csv.DictReader(stream))


def read(name):
    return json.loads((OUT/name).read_text())


def pct(value):
    return f'{float(value):.2%}' if value not in ('',None) else '—'


def table(r):
    return '| ' + ' | '.join(map(str,r)) + ' |'

def calibration_figure(payload):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,ax=plt.subplots(figsize=(7.5,4),layout='constrained')
    for label,file in [('Global','conservative_threshold_sweep.csv'),('Two thresholds','role_specific_threshold_sweep.csv')]:
        valid=[r for r in rows(file) if all(r.get(k) and float(r[k])>=v for k,v in payload['floors'].items())]
        ax.scatter([100*float(r['manipulated_object_mean_recall']) for r in valid],
                   [100*float(r['bg_coverage']) for r in valid],s=9,alpha=.45,label=label)
    for key,r in payload['frozen'].items():
        ax.scatter(100*r['manipulated_object_mean_recall'],100*r['bg_coverage'],s=90,marker='*',label=f'Frozen {key}')
    ax.set(xlabel='Manipulated object recall, mean of visible frames (%)',ylabel='Predicted background coverage (%)',
           xlim=(95,100.1),title='Development only, candidates meeting aggregate and other-role floors')
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig(OUT/'figures/threshold_calibration.png',dpi=160)
    plt.close(fig)


def main():
    if not (OUT/'visual_evaluation/gallery_version.json').is_file():
        render_comparisons()
    if not (OUT/'contact_validation.json').is_file():
        audit_recorded_contacts()
    validate_artifacts()
    update_legacy()
    evaluate_subgroups()
    write_report.main()
    source=read('test_task_manifest.json')
    public=read('dataset_manifest_public.json')
    public.update(source_hf_dataset=source['source_dataset'],source_revision=source['source_revision'],
                  frozen_manifest_sha256=train.sha(OUT/'test_task_manifest.json'))
    train.atomic_json(OUT/'dataset_manifest_public.json',public)
    report=OUT/'EXPERIMENT_REPORT.md'
    original=report.read_text()
    original='\n'.join(line for line in original.splitlines()
        if not line.startswith(('- The saved final comparison covers','- The report includes training curves. Paired RGB','- Source:')))
    pairs=[r for r in rows('consolidated_evaluation_metrics.csv')
           if r['split'] in ('development','demo_holdout','task_disjoint') and r['model']!='oracle']
    arrays=train.load_arrays()
    for split,code in [('development',1),('task_disjoint',2),('demo_holdout',3)]:
        labels=Targets(arrays,np.flatnonzero(arrays['split']==code))
        pairs.append(dict(split=split,model='oracle',map='raw',threshold=.5,n=len(labels.valid),
                          operating_point='binary_occupancy_reference',**labels.evaluate(labels.binary_y,True)))
    history=rows('historical_benchmark_metrics.csv')
    holdout=rows('previous_holdout_metrics.csv')
    groups=[*pairs,*history,*holdout]
    fields=list(dict.fromkeys(k for r in groups for k in r))
    with (OUT/'consolidated_evaluation_metrics.csv.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader();w.writerows(groups)
    (OUT/'consolidated_evaluation_metrics.csv.tmp').replace(OUT/'consolidated_evaluation_metrics.csv')
    raw_index={(r['split'],r['model']):r for r in pairs if r['map']=='raw'}
    lines=['## Completion audit','',
      f"The pinned source for the expanded LIBERO demonstrations is `{source['source_dataset']}` at `{source['source_revision']}`. See the [published manifest](dataset_manifest_public.json) and [frozen split provenance](test_task_manifest.json).",'',
      'This update uses the existing checkpoints and images. The previously published 576-frame test, the historical benchmark, and the 336-frame holdout have already been inspected. The 768-frame demonstration holdout is evaluated with thresholds frozen from the 1,152 development images.',
      '',
      '- [Consolidated metrics](consolidated_evaluation_metrics.csv) and [historical 30/60 benchmark](historical_benchmark_metrics.csv).',
      '- [Previous 336-frame holdout](previous_holdout_metrics.csv) and [new 768-frame demonstration holdout](demonstration_holdout_metrics.csv).',
      '- [Paired RGB and query panels](visual_evaluation/README.md), [object miss audit](failure_analysis_report.md), [direct cosine feature drift](feature_drift_metrics.csv), and [simulator-label audit](annotation_validation.json).',
      '- [Frozen threshold audit](calibration_comparison.json), [integrated timings](integrated_latency_metrics.json), and [integrated policy parity](policy_parity_validation.json).',
      '',
      '### Metrics and paired results','',
      'Predicted background coverage is (TN + FN) / valid patch mass. Correct background mass fraction is TN / valid patch mass. Pooled fractional counts weight each patch by its fractional validity and foreground occupancy. Mean per-frame metrics weight each defined frame equally. Binary metrics require validity >0.5 and foreground occupancy ≥0.5.',
      '',
      'Pooled role recall divides summed protected role mass by summed visible role mass. Mean visible-frame recall averages each frame’s role recall. The earlier role CSV accidentally duplicated the pooled statistic in both columns. Published aggregate results remain in the earlier table, with independently calculated metrics in the completion CSV. An own-query miss and a union miss have different definitions: another query can protect a pixel even if its designated query misses.',
      '',
      table(('Split','RAW model','Threshold','FG recall','BG precision','BG coverage','BG IoU','Mean manipulated role recall','Own-query manipulated misses')),
      table(('---',)*9)]
    focus=('e2','previous_e3','epoch26','global','role_specific')
    for r in groups:
        if r['map']!='raw' or r['model'] not in focus or r['split']=='development':continue
        if r.get('operating_point') not in ('',None,'frozen_source','expanded_frozen'):continue
        tau=r['threshold']
        if r.get('manip_threshold') and r['manip_threshold']!=tau:tau=r['manip_threshold']+' / '+tau
        lines.append(table((r['split'],r['model'],tau,*(pct(r.get(k)) for k in
          ('fg_recall','bg_precision','bg_coverage','bg_iou','manipulated_object_mean_recall')),
          r.get('manipulated_object_own_query_misses','—'))))
    cf=read('calibration_comparison.json')
    calibration_figure(cf)
    lines.extend(['','Historical thresholds chosen on the 30-image development partition appear as historical_dev30 in the CSV. The historical and previous holdout masks retain their legacy oracle semantics. Original Meta predictions were reused on the 90-frame benchmark. No claim is made about original Meta on splits without compatible saved scores.',
      'E2 and E3 epoch zero share the original block and E2 projection, so the matched E2 row is the initialization comparison. Oracle rows classify at 50% occupancy; they can score below one when evaluated with fractional labels.',
      '', '### Protection and object misses','',
      'Calibration searched global thresholds and a bounded pair of thresholds for manipulated queries versus all other queries. Both choices used development only. The test results measure the frozen thresholds. Failure counters from the published report refer to the designated-query misses; union failures are reported independently.',
      '', '![Development threshold trade-off](figures/threshold_calibration.png)', ''])
    lines.extend(['[Legacy role metrics](legacy_role_diagnostics.csv) · [Legacy task and demo metrics](legacy_task_demo_metrics.csv). Legacy query or role unions are never interpreted as disjoint instances.',''])
    lines.extend(['[Expanded task and demo results](expanded_task_demo_metrics.csv) · [Worst observations](worst_observations.csv) · [RAW query-visibility sensitivity](runtime_query_visibility_sensitivity.csv). The sensitivity table applies the same thresholds to all real slots, including queries with annotated absence.',''])
    for name,choice in cf['frozen'].items():
        lines.append(f"- {name}: {choice['manip_threshold']:.3f} manipulated / {choice['other_threshold']:.3f} other. Development mean manipulated recall {pct(choice['manipulated_object_mean_recall'])}, coverage {pct(choice['bg_coverage'])}.")
    fail=rows('failure_analysis.csv')
    for role in ('manipulated_object','destination_object'):
        f=[r for r in fail if r['role']==role and r['epoch26_own_recall']=='0.0']
        c=Counter(r['task_id'].split('/')[-1] for r in f)
        lines.append(f"- Epoch-26 own-query misses for {role}: {len(f)}. Counts by task: {dict(c)}.")
        lines.append(f"  Of these misses, {sum(r['size']=='small' for r in f)} occupy fewer than four patch equivalents, and {sum(r['simulator_gripper_contact']=='True' for r in f)} coincide with recorded gripper contact.")
    one=raw_index['task_disjoint','e2'];two=raw_index['task_disjoint','role_specific']
    lines.extend(['',
        f"On the inspected task-disjoint split, role-specific calibration changed mean manipulated-object recall from {pct(one['manipulated_object_mean_recall'])} for E2 to {pct(two['manipulated_object_mean_recall'])} and coverage from {pct(one['bg_coverage'])} to {pct(two['bg_coverage'])}. Role-specific calibration did not establish equal manipulated-object protection under every split and metric.",
        'Contact is checked in the recorded MuJoCo state. Patch overlap with the gripper and visible area are separate measures of image proximity and size. Partial occlusion and manipulation phase are unresolved where the recorded observation cannot verify them. The score maps and query winners describe the failure patterns without establishing their causes.',
        '', '### Runtime and policy parity',''])
    latency=read('integrated_latency_metrics.json')
    parity=read('policy_parity_validation.json')
    assert latency['status']==parity['status']=='passed'
    assert len({x['uid'] for x in parity['integrated']})==12
    assert all(all(r[key] is True for key in ('block23_equal','fused_equal','projector_equal','action_equal'))
                and r['block24_calls']==1 for r in parity['integrated'])
    lines.extend(['Real deterministic OpenVLA forward calls with passive final-block capture. The adapted block replaces the original final block for those calls, and projected text is cached. Every observation passed bitwise parity for block 23, fused features, projector output and decoded action.',
        '',table(('Mode','End-to-end median (ms)','p95 (ms)','Paired increment median (ms)','Peak allocated (GiB)')),table(('---',)*5)])
    for mode,value in latency['aggregate'].items():
        lines.append(table((mode,f"{value['wall_ms']['median_ms']:.2f}",f"{value['wall_ms']['p95_ms']:.2f}",
            f"{value['paired_increment_from_fresh']['median_ms']:.2f}",f"{value['peak_allocated_bytes']/2**30:.2f}")))
    lines.extend(['','Runtime supplies all actual query slots without the simulator visibility filter used in the offline evaluation. The latency experiment verifies integration and policy parity. It does not validate deployable segmentation accuracy with unfiltered queries.',
                  '', '### Research recommendation','',
                  'Retain E2 as the primary segmentation reference. Conservative E3 is promising for coverage, but the final evidence does not establish equivalent protection of manipulated objects across tasks, complete misses and query protocols. The measurements support a later controlled experiment; they do not establish safe KV reuse or closed-loop success.'])
    report.write_text(original+'\n\n'+'\n'.join(lines)+'\n')
    (OUT/'README.md').write_text('# E3 Expanded LIBERO evaluation\n\n'+'\n'.join([
      '- [Experiment report](EXPERIMENT_REPORT.md)','- [Consolidated metrics](consolidated_evaluation_metrics.csv)',
      '- [Paired RGB gallery](visual_evaluation/README.md)','- [Failure analysis](failure_analysis_report.md)',
      '- [Conservative threshold comparison](calibration_comparison.json)',
      '- [Integrated latency](integrated_latency_metrics.json)','- [Policy parity](policy_parity_validation.json)'])+'\n')
    for md in (OUT/'README.md',GALLERY_README(),report,OUT/'failure_analysis_report.md'):
        for link in re.findall(r'\]\(([^()]+)\)|src="([^"]+)"',md.read_text()):
            target=next(x for x in link if x)
            if '://' not in target and not (md.parent/target).is_file():
                raise FileNotFoundError(f'{md}: {target}')
    for split,n in [('historical_benchmark',60),('previous_holdout',336),('demo_holdout',768),('task_disjoint',576)]:
        matching=[r for r in groups if r['split']==split and r['model']=='epoch26' and r['map']=='raw']
        assert matching and all(int(r['n'])==n for r in matching),(split,n)
    print('[COMPLETION_REPORT] report and local links verified',flush=True)


def GALLERY_README():
    return OUT/'visual_evaluation/README.md'


if __name__=='__main__':main()
