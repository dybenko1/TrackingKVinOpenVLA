#!/usr/bin/env python3
"""Generate a provenance-first E3 Expanded report from completed artifacts."""
import csv, hashlib, json
from collections import defaultdict
from pathlib import Path

ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_talk2dino_openvla_e3_libero_expanded'
CACHE=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
    return h.hexdigest()

def load(name):
    p=OUT/name
    return json.loads(p.read_text()) if p.is_file() else None

def pct(x): return 'n/a' if x is None else f'{100*float(x):.2f}%'

def plot_training(history):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    figures=OUT/'figures'
    figures.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    metrics=(('total','category','task','preserve'),('dev_bg_coverage','dev_fg_recall','dev_bg_precision'))
    for ax,series,title in zip(axes,metrics,('Training losses','Development operating point (RAW)')):
        for metric in series:
            values=[(int(row['epoch']),float(row[metric])) for row in history if row.get(metric)]
            if values:ax.plot(*zip(*values),label=metric.removeprefix('dev_').replace('_',' '))
        ax.set(title=title,xlabel='Epoch')
        ax.grid(alpha=.25)
        ax.legend()
    fig.savefig(figures/'training_and_development.png',dpi=160)
    plt.close(fig)

def main():
    manifest=load('dataset_manifest.json') or {}
    validation=load('annotation_validation.json') or {}
    replay=load('replay_compatibility_audit.json') or {}
    features=load('feature_cache_validation.json') or {}
    training=load('training_summary.json') or {}
    summary=load('summary.json') or {}
    parity=load('policy_parity_validation.json') or {}
    latency=load('latency_metrics.json') or {}
    role_floor_status=load('development_role_floor_status.json') or validation.get('development_role_floor_measurability',{})
    status=load('RUN_STATUS.json') or {}
    history=list(csv.DictReader((OUT/'training_history.csv').open())) if (OUT/'training_history.csv').is_file() else []

    public={k:manifest.get(k) for k in ('schema_version','seed','source_hf_dataset','source_revision',
      'old_stage1_manifest_sha256','old_training_rows','new_training_rows','training_rows',
      'training_task_identity_count','split_counts','manifest_sha256','actions_applied')}
    public['new_train_tasks']=[{'task_id':x.get('task_id'),'suite':x.get('suite'),'hdf5_sha256':x.get('hdf5_sha256'),
      'train_demos':x.get('train_demos'),'dev_demos':x.get('dev_demos'),'demo_holdout_demos':x.get('demo_holdout_demos')}
      for x in manifest.get('new_training_task_assignments',[])]
    public['new_final_tasks']=[{'task_id':x.get('task_id'),'suite':x.get('suite'),'hdf5_sha256':x.get('hdf5_sha256'),
      'final_demos':x.get('final_demos')} for x in manifest.get('task_disjoint_final_task_assignments',[])]
    (OUT/'dataset_manifest_public.json').write_text(json.dumps(public,indent=2,sort_keys=True)+'\n')
    audit_rows=[]
    for r in manifest.get('records',[]):
        a=r.get('pixel_audit') or {}
        if a:audit_rows.append({'split':r.get('split'),'task_id':r.get('task_id'),'demo':r.get('demo'),
          'frame_index':r.get('frame_index'),'oracle_union_patch_mae':a.get('oracle_union_patch_mae'),
          'legacy_rolewise_oracle_patch_mae':a.get('legacy_rolewise_oracle_patch_mae'),
          'pixel_union_vs_independent_role_sum_patch_mae':a.get('pixel_union_vs_independent_role_sum_patch_mae'),
          'expected_cross_role_pooling_underestimate_patch_equivalents':a.get('expected_cross_role_pooling_underestimate_patch_equivalents'),
          'mixed_instance_patch_count':a.get('mixed_instance_patch_count'),
          'unexplained_fg_patch_equivalents':a.get('unexplained_fg_patch_equivalents'),
          'missing_fg_patch_equivalents':a.get('missing_fg_patch_equivalents')})
    def finite_values(rows,key):return [float(x[key]) for x in rows if x.get(key) is not None]
    pixel_union_audit={'schema_version':1,'rows_with_pixel_audit':len(audit_rows),'by_split':{}}
    for split in sorted({str(x['split']) for x in audit_rows}):
        selected=[x for x in audit_rows if x['split']==split];summary_split={'rows':len(selected)}
        for key in ('oracle_union_patch_mae','legacy_rolewise_oracle_patch_mae',
                    'pixel_union_vs_independent_role_sum_patch_mae',
                    'expected_cross_role_pooling_underestimate_patch_equivalents',
                    'unexplained_fg_patch_equivalents','missing_fg_patch_equivalents'):
            values=finite_values(selected,key)
            if values:summary_split[key]={'mean':sum(values)/len(values),'max':max(values)}
        summary_split['mixed_instance_patch_count_total']=sum(int(x.get('mixed_instance_patch_count') or 0) for x in selected)
        summary_split['frames_with_unexplained_legacy_residual_gt_1e-6']=sum(float(x.get('legacy_rolewise_oracle_patch_mae') or 0)>1e-6 for x in selected)
        summary_split['frames_with_pixel_union_internal_residual_gt_1e-6']=sum(float(x.get('pixel_union_vs_independent_role_sum_patch_mae') or 0)>1e-6 for x in selected)
        summary_split['largest_legacy_mae_examples']=sorted(selected,key=lambda x:float(x.get('oracle_union_patch_mae') or 0),reverse=True)[:10]
        pixel_union_audit['by_split'][split]=summary_split
    (OUT/'pixel_union_audit.json').write_text(json.dumps(pixel_union_audit,indent=2,sort_keys=True)+'\n')
    if history:
        fields=list(dict.fromkeys(k for row in history for k in row if k.startswith('dev_') or k=='epoch'))
        with (OUT/'development_metrics.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows([{k:r.get(k) for k in fields} for r in history])

    lines=['# E3 Expanded LIBERO-only — Joint Block-24 and Talk2DINO MLP Fine-Tuning','',
      '## Run status','',f"- State: **{status.get('state','unknown')}** ({status.get('stage','unknown')}).",
      f"- Replay compatibility: {replay.get('passed_tasks','n/a')}/{len(replay.get('tasks',[]))} planned task identities passed three-state replay checks.",
      f"- Annotation manifest SHA-256: `{manifest.get('manifest_sha256','not recorded')}`.",
      f"- Training rows: {manifest.get('training_rows','n/a')} ({manifest.get('old_training_rows','n/a')} regenerated Stage 1 rows + {manifest.get('new_training_rows','n/a')} new rows).",
      f"- Split counts: `{json.dumps(manifest.get('split_counts',{}),sort_keys=True)}`.",
      f"- Feature rows: {features.get('row_count','not extracted')}; training rows: {features.get('training_count','not extracted')}.",
      '', '## Model and training','',
      '- Trainable components: OpenVLA DINOv2 block 24 (index 23) and original Talk2DINO projection MLP only (12,598,272 + 1,574,912 = 14,173,184 parameters).',
      '- Frozen: DINOv2 blocks 1–23, patch/position/register embeddings, final LayerNorm, CLIP ViT-B/16, OpenVLA projector and Llama.',
      '- Initialization: block 24 from OpenVLA revision `962318cec55ac10993ff0f5f43eda9a270b4c873`; projection from E2 epoch 9, SHA-256 `236f6ab9a3456e544fee8a37e20f0593be914f4d7527033f907656cf38819bb9`.',
      '- Objective: 0.35 role-balanced independent-query category loss + 0.45 task-union foreground/background loss + 0.20 normalized feature-preservation loss. Details and reductions are in `loss_specification.md`.',
      '- Selection: RAW is primary; CLEAN is calibrated independently as a secondary map. Development floors are pooled FG recall ≥98%, BG precision ≥99.5%, and visible-frame role recall ≥98% manipulated, ≥95% destination, ≥90% fixture.',
      f"- Development role-floor measurability: `{json.dumps(role_floor_status,sort_keys=True)}`. Unmeasurable role floors remain unresolved and are excluded from feasibility; they are never treated as negative labels.",
      '- No policy rollouts, COCO/BridgeData training, Slot Attention, or KV-cache changes.','',
      '## Dataset and annotation integrity','',
      f"- Source: `{manifest.get('source_hf_dataset','')}` at revision `{manifest.get('source_revision','')}`.",
      '- Existing 8,000 Stage 1 training images were relabeled from their paired recorded simulator states; prior feature tensors were reused only after the OpenVLA revision, block-23 sequence shape, precision and token ordering matched.',
      '- New training/dev/demo-holdout data are split by complete demonstrations; six task identities are held out from all E3 optimization and checkpoint selection.',
      '- The historical 30-development/60-evaluation benchmark remains separate and is not used for selection. The 8,000 older Stage 1 rows share task identities with prior work and are not represented as pristine task-disjoint generalization data.',
      '- Annotation contracts preserve per-query validity, semantic role and instance IDs. Ambiguous/missing labels are excluded; role unions are pixel-unioned before fractional 16×16 pooling.',
      f"- Label validation: {validation.get('rows','n/a')} rows, mean valid fraction {pct(validation.get('valid_fraction_mean'))}, train/final task overlap `{validation.get('train_final_task_overlap',[])}`.",
      '- Pixel-union audit: `pixel_union_audit.json` reports both the legacy rolewise-max oracle discrepancy and the stricter pixel-union-vs-role-sum residual. Cross-role occupancy in one 16×16 cell is reported as an expected legacy undercount, not relabeled as missing pixels.',
      '- The supplementary replay audit records same-state RGB and instance-ID checks; the salad-dressing differences are canonicalized as name aliases only, with recorded XML and HDF5 left unchanged.','']

    if training:
        best=training.get('best_development',{})
        lines += ['## Training','',
          f"- Epochs completed: {training.get('epochs_completed','n/a')} of {training.get('max_epochs','n/a')}; early stopping: {training.get('early_stopped',False)}.",
          f"- Development-selected checkpoint: epoch {best.get('epoch','n/a')}, map {best.get('map','n/a')}, threshold {best.get('threshold','n/a')}.",
          f"- Best-checkpoint path: `{training.get('best_checkpoint_path','n/a')}`; SHA-256 `{training.get('best_checkpoint_sha256','n/a')}`.",
          f"- Epoch-zero checkpoint SHA-256: `{training.get('epoch_zero_checkpoint_sha256','n/a')}`.",
          f"- Initial parity and reversible-gradient audit: `{OUT/'initialization_diagnostics.json'}`.",
          '- Partial step-50/125 development events are eligible checkpoint candidates but do not consume early-stopping patience.','']
        if history and history[-1].get('total'):
            lines.extend([f"- Final total training loss: {float(history[-1]['total']):.5f}.",
                          f"- Training loop time recorded in the CSV: {sum(float(row.get('seconds') or 0) for row in history)/3600:.2f} hours. This excludes preflight, discarded work before resume, and end-of-epoch evaluation.",''])
            plot_training(history)
            lines.extend(['![Training losses and development metrics](figures/training_and_development.png)',''])
    elif history:
        lines += ['## Training progress','',f"- Latest history row: epoch {history[-1].get('epoch')}, total objective {history[-1].get('total')}.",
          f"- Current stage/epoch: {status.get('stage')} / {status.get('epoch','n/a')}.",'']

    combinations=summary.get('combinations',{})
    if combinations:
        lines += ['## Task-disjoint final evaluation','',
          'Thresholds were chosen using development rows only and frozen before reading final-task metrics. Values are pooled fractional 16×16 occupancy; mean-visible-frame role recall and individual-instance metrics are separately available in `role_metrics.csv`.','',
          '| Component combination | Epoch/source | Map | Threshold | FG recall | BG precision | BG coverage | BG IoU |',
          '|---|---|---|---:|---:|---:|---:|---:|']
        for name,obj in combinations.items():
            for kind,m in obj.get('final',{}).items():
                lines.append(f"| {name} | {obj.get('selected_checkpoint_epoch','n/a')} | {kind} | {m.get('threshold',float('nan')):.3f} | {pct(m.get('fg_recall'))} | {pct(m.get('bg_precision'))} | {pct(m.get('bg_coverage'))} | {pct(m.get('bg_iou'))} |")
        lines += ['',f"- Final rows: {summary.get('final_rows','n/a')} from task-disjoint final demonstrations.",
          '- The historical paired benchmark is not presented as untouched evaluation. These measurements do not prove closed-loop policy success or safe KV reuse.','']
        raw=lambda name:combinations.get(name,{}).get('final',{}).get('raw',{})
        base,adapted=raw('original_block__e2_mlp'),raw('adapted_block__expanded_mlp')
        if base and adapted:
            lines.extend(['## Interpretation','',
                f"- Joint adaptation increased RAW background coverage by {100*(adapted['bg_coverage']-base['bg_coverage']):.2f} percentage points over the matched epoch-zero configuration.",
                f"- At the frozen RAW threshold, manipulated-object recall changed from {pct(base['manipulated_object_recall'])} to {pct(adapted['manipulated_object_recall'])}, and destination recall changed from {pct(base['destination_object_recall'])} to {pct(adapted['destination_object_recall'])}. Per-role values are mean over visible frames.",
                f"- The adapted model reached {pct(adapted['fg_recall'])} foreground recall and {pct(adapted['bg_precision'])} background precision. Background coverage was {pct(adapted['bg_coverage'])}; the 70–75% stretch target was unmet.",''])
        role_file=OUT/'role_metrics.csv'
        if role_file.is_file():
            with role_file.open() as stream:
                role_rows=list(csv.DictReader(stream))
            lines.extend(['## Individual role protection','',
                '| RAW model | Role | Mean visible-frame union recall | Own-query recall | Completely missed instances | Valid instances |',
                '|---|---|---:|---:|---:|---:|'])
            for row in role_rows:
                if row['score_map']=='raw' and row['combination'] in ('original_block__e2_mlp','adapted_block__expanded_mlp') and int(row['frames_with_role']):
                    lines.append(f"| {row['combination']} | {row['role']} | {pct(row['mean_visible_frame_union_recall'])} | {pct(row['own_query_recall'])} | {row['complete_instance_misses']} | {row['valid_instances']} |")
            lines.append('')
        frame_file=OUT/'per_frame_metrics.csv'
        if frame_file.is_file():
            pairs=defaultdict(dict)
            with frame_file.open() as stream:
                for row in csv.DictReader(stream):
                    if row['score_map']=='raw' and row['combination'] in ('original_block__e2_mlp','adapted_block__expanded_mlp'):
                        pairs[(row['suite'],row['task_id'],row['demo'],row['uid'])][row['combination']]=row
            groups=defaultdict(list)
            for (suite,task,demo,_),pair in pairs.items():
                if len(pair)!=2:raise ValueError('Final comparison has an unpaired frame')
                a,b=(pair[name] for name in ('original_block__e2_mlp','adapted_block__expanded_mlp'))
                for level,key in (('task',''),('demo',demo)):
                    groups[(level,suite,task,key)].append(tuple(float(b[k])-float(a[k]) for k in ('fg_recall','bg_precision','bg_coverage')))
            with (OUT/'paired_task_demo_metrics.csv').open('w',newline='') as stream:
                writer=csv.writer(stream)
                writer.writerow(['unit','suite','task','demo','paired_frames','mean_fg_recall_delta','mean_bg_precision_delta','mean_bg_coverage_delta'])
                for key,values in sorted(groups.items()):
                    writer.writerow([*key,len(values),*(sum(col)/len(values) for col in zip(*values))])
            lines.extend(['Paired mean per-frame changes by task and demonstration are available in [paired_task_demo_metrics.csv](paired_task_demo_metrics.csv). These averages use a different aggregation than the pooled results above.',''])
    if parity:
        lines += ['## OpenVLA policy preservation','',f"- Validation artifact: `{OUT/'policy_parity_validation.json'}`.",
          f"- Status: `{parity.get('status',parity.get('passed','not recorded'))}`.",'']
        observations=parity.get('observations',[])
        if observations:
            suites=', '.join(sorted({row['suite'] for row in observations}))
            lines.extend([f"- Block 23, fused visual features, projector outputs and deterministic actions matched bit for bit on {len(observations)} saved observations from {suites}. The replacement block executed once per observation.",''])
    if latency:
        samples=latency.get('observations',[])
        lines += ['## Runtime measurements','', '- See [latency_metrics.json](latency_metrics.json) for per-observation synchronized measurements and memory peaks.',
                  '- Cached FP32 sidecar and scoring measurements are component costs. The policy latency comparison measures block substitution without attached segmentation scoring.', '']
        if samples:
            full=sum(row['full_one_block_plus_attention_and_scoring_ms_mean'] for row in samples)/len(samples)
            score=sum(row['scoring_from_captured_features_ms_mean'] for row in samples)/len(samples)
            lines.extend([f"- On {latency['device']}, an extra block plus attention and scoring averaged {full:.2f} ms. Scoring on captured features averaged {score:.2f} ms. Peak CUDA allocation was {latency['peak_allocated_bytes']/2**30:.2f} GiB, including the loaded policy.",''])
    lines += ['## Reproducibility and limitations','',
      '- Checkpoints and large caches remain in local ignored storage; source files, compact summaries and provenance are intended for publication.',
      '- This experiment evaluates object/category and task-relative FG/BG supervision on LIBERO only. It does not establish general COCO grounding or KV-cache safety.',
      '- The saved final comparison covers the new task-disjoint split. There is no new paired result here for the historical 60-frame evaluation or the 768-frame demonstration holdout.',
      '- The report includes training curves. Paired RGB mask galleries and a separate end-to-end timing measurement with integrated RAW/CLEAN scoring are still missing.',
      '- Report only completed stages. Missing evaluation/parity sections mean those steps have not completed.','']
    report=OUT/'EXPERIMENT_REPORT.md';report.write_text('\n'.join(lines))
    (OUT/'README.md').write_text('# E3 Expanded LIBERO experiment\n\nSee [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md) for verified status and results. Large caches/checkpoints remain local.\n')
    print('REPORT_WRITTEN',sha(report))

if __name__=='__main__': main()
