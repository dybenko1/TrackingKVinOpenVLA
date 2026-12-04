#!/usr/bin/env python3
"""Finalize compact reporting for completed bounded intervention stages.

This preserves an explicit PARTIAL_DIAGNOSTIC status while recording what the
added sequential-attention and query/role action interventions established.
"""
import csv,hashlib,json,statistics,time
from pathlib import Path
import numpy as np

ROOT=Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
OUT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis'
PARENT=ROOT/'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/EXPERIMENT_REPORT.md'
MARK='## Addendum — Mechanistic failure diagnosis'

def read_csv(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def write_csv(p,rows):
    if not rows:return
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n');w.writeheader();w.writerows(rows)
def readj(p):return json.loads(Path(p).read_text())
def mean(x):return float(np.mean(x)) if x else None
def nfmt(x,d=5):return 'n/a' if x is None else f'{x:.{d}f}'

def main():
    seq=read_csv(OUT/'sequential_attention_feedback_metrics.csv')
    summary=readj(OUT/'sequential_attention_feedback_summary.json')
    role_rows=read_csv(OUT/'oracle_role_refresh_interventions.csv')
    layer_rows=read_csv(OUT/'source_and_layer_intervention_metrics.csv') if (OUT/'source_and_layer_intervention_metrics.csv').exists() else []
    # Machine-readable artifact requested by the study: the two sequential
    # attention arms share the saved observation sequence within each tau.
    write_csv(OUT/'common_sequence_replay_metrics.csv',seq)
    first=[]
    by={}
    for r in seq:
        by.setdefault((r['threshold'],int(r['task_id']),int(r['state_id']),r['condition']),[]).append(r)
    for (tau,tid,sid,cond),rs in sorted(by.items()):
        rs.sort(key=lambda x:int(x['step']))
        row=next((r for r in rs if int(r['step'])>0 and r['token_agreement']!='True'),None)
        first.append({'threshold':tau,'task_id':tid,'state_id':sid,'condition':cond,
            'first_action_token_divergence_step':int(row['step']) if row else None,
            'first_differing_action_token_index':row.get('first_differing_action_token') if row else None,
            'divergent_action_decisions':sum(r['token_agreement']!='True' for r in rs if int(r['step'])>0),
            'observations':len(rs),'observation_source_threshold':tau,
            'scope':'same saved sequence for the two attention conditions at each threshold; not cross-threshold paired'})
    write_csv(OUT/'first_divergence_summary.csv',first)
    # Per-threshold equal-scenario summary; scenario is the experimental unit.
    lines=[]
    for tau in ('0.475','0.500'):
        for cond in ('rolling_assembled_attention','rolling_previous_fresh_attention'):
            cells=[x for x in summary['condition_summary'] if x['threshold']==tau and x['condition']==cond]
            lines.append({'threshold':tau,'condition':cond,'scenarios':len(cells),
                'mean reuse tokens':mean([x['reuse_count_mean'] for x in cells]),
                'mean translation MAE':mean([x['translation_mae_mean'] for x in cells]),
                'mean rotation MAE':mean([x['rotation_mae_mean'] for x in cells]),
                'mean token agreement':mean([x['exact_fresh_token_agreement_rate'] for x in cells]),
                'mean action-token differences':mean([x['differing_action_token_count_mean'] for x in cells])})
    # Query variants compared against their baseline, then role targeting
    # compared with five same-budget random draws and a high-attention control.
    query_summary=[]
    for r in role_rows:
        try:meta=json.loads(r['intervention'])
        except Exception:meta={}
        if meta.get('type')=='query':query_summary.append(r)
    role_groups={}
    for r in role_rows:
        try:meta=json.loads(r['intervention'])
        except Exception:meta={}
        if meta.get('type') not in ('role','role_union'):continue
        role=meta.get('role','all_task_roles');cell=(int(r['task_id']),int(r['state_id']),r['threshold'])
        role_groups.setdefault((role,cell),{})['target']=float(r['translation_mae'])
        controls=[q for q in role_rows if int(q['task_id'])==cell[0] and int(q['state_id'])==cell[1] and q['threshold']==cell[2]]
        rnd=[];high=[]
        for q in controls:
            try:qm=json.loads(q['intervention'])
            except Exception:continue
            if qm.get('matched_to')==('oracle_refresh_'+role if role!='all_task_roles' else 'oracle_refresh_all_task_roles'):
                if qm.get('type')=='random_control':rnd.append(float(q['translation_mae']))
                if qm.get('type')=='high_attention_control':high.append(float(q['translation_mae']))
        role_groups[(role,cell)]['random']=mean(rnd);role_groups[(role,cell)]['high_attention']=mean(high)
    role_effects={}
    for (role,cell),d in role_groups.items():
        x=role_effects.setdefault(role,{'cells':0,'target_vs_random_error_reduction':[],'target_vs_high_attention_error_reduction':[]})
        x['cells']+=1
        if d.get('random') is not None:x['target_vs_random_error_reduction'].append(d['random']-d['target'])
        if d.get('high_attention') is not None:x['target_vs_high_attention_error_reduction'].append(d['high_attention']-d['target'])
    role_compact={k:{'cells':v['cells'],'equal_cell_translation_error_reduction_vs_random':mean(v['target_vs_random_error_reduction']),
        'cells_target_better_than_random':sum(z>0 for z in v['target_vs_random_error_reduction']),
        'equal_cell_translation_error_reduction_vs_high_attention':mean(v['target_vs_high_attention_error_reduction']),
        'cells_target_better_than_high_attention':sum(z>0 for z in v['target_vs_high_attention_error_reduction'])} for k,v in role_effects.items()}
    # Query summaries are deliberately action-level and small-sample.
    query_by={}
    for r in query_summary:
        query_by.setdefault(r['condition'],[]).append(r)
    query_compact={k:{'cells':len(v),'mean_translation_mae':mean([float(r['translation_mae']) for r in v]),
        'mean_rotation_mae':mean([float(r['rotation_mae']) for r in v]),
        'exact_fresh_token_matches':sum(r['exact_fresh_token_match']=='True' for r in v),
        'mean_added_refresh_tokens':mean([float(r['added_refresh_vs_baseline']) for r in v])} for k,v in query_by.items()}
    layer_summary=[]
    for mode in ('B2_current_fresh_reference_injection','B4_hybrid_hidden_recompute'):
        for group in sorted({r['layer_group'] for r in layer_rows if r['mode']==mode}):
            q=[r for r in layer_rows if r['mode']==mode and r['layer_group']==group]
            layer_summary.append({'mode':mode,'layer_group':group,'cells':len(q),
                'mean_translation_mae_vs_fresh':mean([float(r['translation_mae_vs_fresh']) for r in q]),
                'mean_rotation_mae_vs_fresh':mean([float(r['rotation_mae_vs_fresh']) for r in q]),
                'fresh_token_match_rate':mean([r['fresh_reference_tokens_match']=='True' for r in q]),
                'mean_translation_mae_vs_baseline':mean([float(r['translation_mae_vs_selective_baseline']) for r in q])})
    overlap_summary=[]
    for tau in ('0.475','0.500'):
        for cond in ('rolling_assembled_attention','rolling_previous_fresh_attention'):
            q=[r for r in seq if r['threshold']==tau and r['condition']==cond and int(r['step'])>0]
            per_cell={}
            for r in q:
                per_cell.setdefault((int(r['task_id']),int(r['state_id'])),[]).append(r)
            cell_stats=[]
            for rs in per_cell.values():
                cell_stats.append({k:mean([float(x[k]) for x in rs]) for k in
                    ('attention_protected_jaccard','attention_protected_replaced_count',
                     'refresh_mask_fresh_attention_jaccard','refresh_mask_changed_count',
                     'fresh_attention_added_refresh_count','fresh_attention_removed_refresh_count')})
            stats={k:mean([x[k] for x in cell_stats]) for k in cell_stats[0]} if cell_stats else {}
            overlap_summary.append({'threshold':tau,'condition':cond,'cells':len(cell_stats),**stats})
    overlap_rows=[]
    for r in seq:
        if int(r['step'])==0:continue
        overlap_rows.append({k:r.get(k) for k in ('task_id','state_id','threshold','step','condition',
            'attention_source_step','semantic_fg_count','streak_due_count','attention_protected_count',
            'fresh_attention_protected_count','attention_protected_intersection_count',
            'attention_protected_union_count','attention_protected_jaccard','attention_protected_replaced_count',
            'refresh_mask_fresh_attention_jaccard','refresh_mask_changed_count',
            'fresh_attention_added_refresh_count','fresh_attention_removed_refresh_count')})
    write_csv(OUT/'attention_protection_overlap.csv',overlap_rows)
    # Append a clearly scoped supplement, replacing a previous generated one.
    report=OUT/'DIAGNOSTIC_REPORT.md';txt=report.read_text();txt=txt.split(MARK)[0].rstrip()
    txt=txt.replace('`layerwise_hidden_state_metrics.csv`, B1/B3/B4, layer-restricted substitutions, and source-generation replay are not yet available.',
        '`layerwise_hidden_state_metrics.csv`, B1 historical-source cleaning, B3 historical-source substitution, and multi-generation source-history replay are not yet available. Bounded B2 current-Fresh injection and B4 hybrid-hidden recomputation are reported in the addendum.')
    txt=txt.replace('The small JS and high rank correlation suggest modest score distortion in that one pair, but do not test whether top-10% selection changes on a subsequent decision.',
        'The small JS and high rank correlation suggest modest score distortion in that one pair. The addendum separately measures exact top-10% protection-set and final refresh-mask changes over the sequential fixed-observation replay.')
    txt=txt.replace('| C: attention feedback | Distortion observed; harmful feedback not established | 18 fixed-frame score comparisons and 12 C0/C1/C2 fixed-budget action comparisons; C1 effects reverse between thresholds. | Exact protection-set overlap and sequential previous-Fresh attention replay, with matched random swaps. |',
        '| C: attention feedback | Attention-score distortion is measured; consistent action benefit from Fresh-attention feedback was not observed in this bounded replay | 18 fixed-frame score comparisons, 12 C0/C1/C2 fixed-budget action cells, 372 sequential paired decisions, and exact set-overlap accounting. | Scenario-clustered translation-error intervals include zero at both thresholds; no task-success inference. |')
    txt=txt.replace('Remaining work includes common-observation sequential policy replay and teacher-forced common-prefix logits; query-conditioned action interventions; oracle-role refresh vs random/high-attention controls; source/current simulator instance-level feature drift; multi-generation source decomposition; B1/B3/B4 and layer-restricted interventions; exact attention mask overlap and sequential feedback; clustered uncertainty intervals; and the full requested figure suite.',
        'Remaining work includes teacher-forced common-prefix logits; replay of multiple thresholds on one identical observation sequence; B1 historical-source cleaning and B3 historical-source substitution; multi-generation source decomposition; manipulation-phase feature-drift analysis; full confidence/cluster analysis; and the full requested figure suite.')
    body=['',MARK,'',
      'This supplement adds the completed fixed-observation sequential attention comparison, exact bounded protection-set accounting, and bounded single-decision query/role refresh interventions. The parent diagnosis remains **partial**: historical-source cleaning, teacher-forced logits, cross-threshold identical-observation replay, multi-generation source tracing, and the full requested visual suite remain outstanding.','',
      '### Sequential previous-Fresh attention comparison','',
      'At each decision, both conditions process the same saved RGB observation and compare their free-running seven-token action against a separate fully Fresh forward on that exact observation. Each condition owns its cache and streak. The `rolling_previous_fresh_attention` branch uses Fresh attention from the preceding observation for the next selector; the baseline uses preceding assembled attention. No action is applied to the simulator. Thresholds use their own recorded observation sequences, so results are paired within threshold and are not cross-threshold paired.','',
      '| FG threshold | Attention history | Scenario cells | Mean reuse tokens | Token agreement with same-frame Fresh | Translation MAE | Rotation MAE |','|---:|---|---:|---:|---:|---:|---:|']
    for x in lines:body.append(f"| {x['threshold']} | {x['condition']} | {x['scenarios']} | {nfmt(x['mean reuse tokens'],1)} | {nfmt(x['mean token agreement']*100 if x['mean token agreement'] is not None else None,1)}% | {nfmt(x['mean translation MAE'])} | {nfmt(x['mean rotation MAE'])} |")
    body+=['',f"The analysis contains {len(seq)} frame-condition rows and {summary['paired_step_count']} paired selective decisions across six scenario cells per threshold. Scenario-cluster bootstrap intervals for the mean paired translation-error reduction (`previous Fresh` minus `assembled`) were approximately [{nfmt(summary['scenario_cluster_bootstrap']['0.475:translation_error_reduction_previous_fresh_minus_assembled']['cluster_bootstrap_95pct_percentile_interval'][0])}, {nfmt(summary['scenario_cluster_bootstrap']['0.475:translation_error_reduction_previous_fresh_minus_assembled']['cluster_bootstrap_95pct_percentile_interval'][1])}] at 0.475 and [{nfmt(summary['scenario_cluster_bootstrap']['0.500:translation_error_reduction_previous_fresh_minus_assembled']['cluster_bootstrap_95pct_percentile_interval'][0])}, {nfmt(summary['scenario_cluster_bootstrap']['0.500:translation_error_reduction_previous_fresh_minus_assembled']['cluster_bootstrap_95pct_percentile_interval'][1])}] at 0.500. Both intervals include zero. This bounded fixed-sequence result does not support a consistent action-error benefit from replacing assembled attention with previous-step Fresh attention. Agreement with Fresh is not task correctness.",'',
      'Outputs: `sequential_attention_feedback_metrics.csv`, `sequential_attention_feedback_summary.json`, `common_sequence_replay_metrics.csv`, and `first_divergence_summary.csv`.','',
      '### Exact protection-set overlap','',
      'For every selective decision, the current semantic foreground and streak-due set are held fixed. The reported comparison ranks the current background using (a) the condition’s previous attention and (b) same-frame Fresh attention. Thus this isolates attention ranking on a common current mask; it is a same-frame counterfactual and not an additional policy run. Values below first average decisions within each scenario cell, then weight six scenario cells equally.','',
      '| Threshold | Attention history | Cells | Attention protected-set Jaccard | Protected tokens changed | Final refresh-mask Jaccard | Final mask tokens changed | Fresh ranking adds / removes refreshes |','|---:|---|---:|---:|---:|---:|---:|---:|']
    for x in overlap_summary:body.append(f"| {x['threshold']} | {x['condition']} | {x['cells']} | {nfmt(x.get('attention_protected_jaccard'),3)} | {nfmt(x.get('attention_protected_replaced_count'),1)} | {nfmt(x.get('refresh_mask_fresh_attention_jaccard'),3)} | {nfmt(x.get('refresh_mask_changed_count'),1)} | {nfmt(x.get('fresh_attention_added_refresh_count'),1)} / {nfmt(x.get('fresh_attention_removed_refresh_count'),1)} |")
    body+=['','Per-decision counts are in `attention_protection_overlap.csv`. Since previous-Fresh and assembled scores are applied to the same current foreground and streak mask, any change in the union refresh mask is attributable to the protected-background ranking under the recorded top-10% rule.','',
      '### Query-conditioned and oracle-role single-decision actions','',
      'Each variant branches independently from the same step-0 Fresh cache, uses the same step-1 saved observation, and is evaluated against a same-frame fully Fresh action reference. It does not mutate another condition or apply actions in LIBERO. Query encodings use the frozen CLIP text tower, original seven templates and frozen E3 projection. Role refreshes only add currently reused patches with positive fractional occupancy; random and high-attention controls receive equal additional-token budgets.','',
      '| Query variant | Cells | Mean extra refreshed tokens | Mean translation MAE | Mean rotation MAE | Exact Fresh token matches |','|---|---:|---:|---:|---:|---:|']
    for k,v in sorted(query_compact.items()):body.append(f"| {k} | {v['cells']} | {nfmt(v['mean_added_refresh_tokens'],1)} | {nfmt(v['mean_translation_mae'])} | {nfmt(v['mean_rotation_mae'])} | {v['exact_fresh_token_matches']}/{v['cells']} |")
    body+=['','| Targeted role refresh | Scenario cells | Translation error reduction vs matched random | Cells better than random | Translation error reduction vs high-attention | Cells better than high-attention |','|---|---:|---:|---:|---:|---:|']
    for role,v in sorted(role_compact.items()):body.append(f"| {role} | {v['cells']} | {nfmt(v['equal_cell_translation_error_reduction_vs_random'])} | {v['cells_target_better_than_random']}/{v['cells']} | {nfmt(v['equal_cell_translation_error_reduction_vs_high_attention'])} | {v['cells_target_better_than_high_attention']}/{v['cells']} |")
    body+=['','These are selected, bounded one-step action diagnostics, not rollout outcomes. The cell count and role-mask availability are small; a positive difference from Fresh agreement is not evidence of improved task success. Role-targeted versus random differences are descriptive, with the scenario cell as the unit.','',
      '### Layer-group K/V counterfactuals (Hypothesis B)','',
      'B2 substitutes fully Fresh current-observation K/V rows at baseline-reused positions only in one 8-layer group; all other groups use the step-0 cache source. B4 recomputes every visual K/V row in one group from the intervention forward’s current hybrid hidden states, while other groups retain the baseline source rows. Both diagnostics project all K/V rows and claim no savings. Each condition is an independent branch on the same saved step-1 observation. These are not B1 historical-source cleaning or B3 layer-restricted historical-source substitution.','',
      '| Intervention | Layer group | Cells | Translation MAE vs Fresh | Rotation MAE vs Fresh | Exact Fresh token match | Translation MAE vs baseline |','|---|---|---:|---:|---:|---:|---:|']
    for x in layer_summary:body.append(f"| {x['mode']} | {x['layer_group']} | {x['cells']} | {nfmt(x['mean_translation_mae_vs_fresh'])} | {nfmt(x['mean_rotation_mae_vs_fresh'])} | {nfmt(x['fresh_token_match_rate']*100 if x['fresh_token_match_rate'] is not None else None,1)}% | {nfmt(x['mean_translation_mae_vs_baseline'])} |")
    if not layer_rows:body.append('| Not run | — | 0 | n/a | n/a | n/a | n/a |')
    body+=['','Detailed per-layer reused-row K/V distances versus step-0 source and fully Fresh current K/V are in `source_and_layer_intervention_metrics.csv`. These selected interventions can localize action sensitivity but do not prove closed-loop benefit or a deployable cache rule.','',
      '### Current evidence assessment and remaining work','',
      '- **A — Incomplete queries:** omissions are verified and score maps change when omitted noun phrases are added. The appended intervention table now tests action responses on selected one-step observations. It does not establish a closed-loop benefit; available oracle roles do not include exact cabinet/drawer instance masks, and some role categories have no valid occupancy.','',
      '- **B — Contextual K/V inconsistency:** layerwise K/V differences are observed; selected B2 current-Fresh-row injection and B4 hybrid-hidden recomputation measure action-prediction sensitivity in four bounded cells. B1 historical-source cleaning, B3 layer-restricted historical-source substitution, multi-generation context decomposition, and residual hidden-state capture remain unresolved.','',
      '- **C — Attention feedback:** the previous-Fresh-attention intervention is sequential over 31 decisions after each initial prefill, and the exact fixed-mask protection-set overlap is now recorded. Scenario-clustered paired translation intervals include zero at both thresholds; effects are small and mixed. This is evidence against a consistent benefit in this bounded replay, not proof the mechanism never matters.','',
      'Still unavailable: teacher-forced common-prefix logits and full-vocabulary/action-subset distributions; complete common-observation cross-threshold replay; B1 historical-source cleaning and B3 historical-source substitutions; multi-generation source-context decomposition; manipulation-phase source/drift audit; full confidence/cluster analysis and the full requested figure suite. No permanent policy or cache changes were made.','',
      '## Reproducibility artifacts','',
      '- Configuration: `diagnostic_configuration.json`','- Source and data fingerprints: `run_fingerprints.json`','- Status and remaining stages: `RUN_STATUS.json`','- Sequential intervention source: `../experiments/e3_global_hybrid_r5/sequential_attention_feedback.py`','- Query/role intervention source: `../experiments/e3_global_hybrid_r5/run_role_query_action_interventions.py`','- Compact artifact checksums: `artifact_checksums.json`','']
    report.write_text(txt+'\n'+'\n'.join(body))
    # A compact human-readable index and machine-readable summary for reviewers.
    readme='''# Mechanistic KV-reuse failure diagnosis — bounded evidence\n\n**Status: partial diagnostic, not a completed causal investigation.**\n\nStart with [DIAGNOSTIC_REPORT.md](DIAGNOSTIC_REPORT.md). The report separates verified implementation facts, measured associations, controlled fixed-observation interventions, and unresolved causal tests.\n\n## Main artifacts\n\n- [Machine-readable status](RUN_STATUS.json)\n- [Hypothesis evidence summary](hypothesis_evidence_summary.json)\n- [Configuration and thresholds](diagnostic_configuration.json)\n- [Artifact inventory](artifact_inventory.json)\n- [SHA-256 artifact index](artifact_checksums.json)\n- [Sequential attention paired metrics](sequential_attention_feedback_metrics.csv)\n- [Sequential attention aggregate and scenario bootstrap](sequential_attention_feedback_summary.json)\n- [Exact attention protection-set overlap](attention_protection_overlap.csv)\n- [B2/B4 layer-group counterfactuals](source_and_layer_intervention_metrics.csv)\n- [Query and role action interventions](oracle_role_refresh_interventions.csv)\n- [Six representative observation panels](visual_gallery/README.md)\n- [Figures](figures/)\n\nThe sequential replay used saved observations only; no actions were applied to the simulator. No training, new policy rollouts, threshold changes, or permanent cache modifications were made.\n'''
    (OUT/'README.md').write_text(readme)
    (OUT/'summary.json').write_text(json.dumps({'status':'PARTIAL_DIAGNOSTIC',
        'hypothesis_assessment':{'A':'query omissions and score-map changes verified; action benefit remains bounded/inconclusive',
            'B':'age-zero and layerwise K/V context discrepancy observed; causal source/layer tests remain incomplete',
            'C':'attention rankings are similar in single-frame audit; sequential previous-Fresh intervention has no consistent benefit in bounded samples'},
        'sequential_attention':{'frame_condition_rows':len(seq),'paired_selective_steps':summary['paired_step_count'],
            'scenario_count_per_threshold':6,'thresholds':['0.475','0.500'],
            'translation_error_reduction_cluster_bootstrap':summary['scenario_cluster_bootstrap']},
        'role_query_action_interventions':{'rows':len(role_rows),'query_variant_summary':query_compact,'role_targeted_vs_controls':role_compact},
        'attention_protection_overlap':overlap_summary,
        'layer_group_interventions':{'rows':len(layer_rows),'summary':layer_summary,'projection_skipping_used':False},
        'unresolved':['teacher-forced logits','B1 historical-source cleaning and B3 historical-source substitution','multi-generation source-context interventions','cross-threshold identical observation replay','complete requested visual suite']},
        indent=2,sort_keys=True)+'\n')
    # This plot is a diagnostic aid; preserve all six scenario trajectories
    # behind the equal-scenario mean rather than treating frames as replicates.
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True)
        for ax,tau in zip(axes,('0.475','0.500')):
            for cond,label,color in (('rolling_assembled_attention','assembled attention','#c44e52'),('rolling_previous_fresh_attention','previous Fresh attention','#4c72b0')):
                d={}
                for r in seq:
                    if r['threshold']==tau and r['condition']==cond and int(r['step'])>0:
                        d.setdefault((int(r['task_id']),int(r['state_id']),int(r['step'])),[]).append(float(r['translation_mae']))
                bystep={}
                for (t,s,step),vals in d.items():bystep.setdefault(step,[]).append(float(np.mean(vals)))
                xs=sorted(bystep);ys=[float(np.mean(bystep[x])) for x in xs]
                ax.plot(xs,ys,label=label,color=color,linewidth=1.8)
            ax.set_title(f'FG threshold {tau}');ax.set_xlabel('Saved observation decision');ax.grid(alpha=.25)
        axes[0].set_ylabel('Decoded translation MAE vs same-frame Fresh')
        axes[-1].legend(frameon=False,fontsize=8);fig.suptitle('Fixed-observation sequential attention intervention (scenario-equal mean)')
        fig.tight_layout();fig.savefig(OUT/'figures/sequential_attention_action_error.png',dpi=160);plt.close(fig)
    except Exception as e:
        (OUT/'figures/sequential_attention_action_error_plot_error.txt').write_text(repr(e)+'\n')
    # The report remains partial until the historical-source B tests,
    # teacher-forcing, and the full visual suite are measured.
    status_path=OUT/'RUN_STATUS.json';status=readj(status_path)
    done=set(status.get('completed_stages',[]))
    done.update(['sequential fixed-observation attention replay (12 cells x 32 frames; 372 paired selective decisions)',
        'bounded query-conditioned and oracle-role single-decision action interventions with matched random/high-attention controls',
        'scenario-cell clustered exploratory bootstrap for sequential attention action differences',
        'B2 current-Fresh K/V injection and B4 hybrid-hidden recomputation across four selected cells and four layer groups',
        'exact same-current-mask sequential attention protected-set and refresh-union overlap'])
    missing=['teacher-forced common-prefix logits and full-vocabulary/action-token-subset distributions',
        'cross-threshold replay on one identical observation sequence',
        'B1 historical-source cleaning, B3 historical-source substitution, and multi-generation historical-source context decomposition',
        'full requested visual suite and manipulation-phase-specific source/dynamics audit']
    status.update({'status':'PARTIAL_DIAGNOSTIC','completed_stages':sorted(done),'sequential_attention_feedback':readj(OUT/'sequential_attention_feedback_status.json'),
        'role_query_action_interventions':readj(OUT/'role_query_action_interventions_status.json'),
        'sequential_frame_rows':len(seq),'role_query_action_rows':len(role_rows),'not_completed':missing,
        'updated_unix':time.time()})
    status_path.write_text(json.dumps(status,indent=2,sort_keys=True)+'\n')
    # Replace stale gap/evidence rows from the earlier bounded run.
    gaps=[
        {'artifact':'common_sequence_replay_metrics.csv','status':'available_bounded','reason':'Paired C0/C1 attention conditions share saved RGB observation sequences within threshold; the two thresholds come from separate historical trajectories.'},
        {'artifact':'first_divergence_summary.csv','status':'available_bounded','reason':'First action-token divergence is measured per saved fixed sequence and condition against same-frame Fresh.'},
        {'artifact':'role_grounding_metrics.csv','status':'partial','reason':'Fractional role reuse exposure and query-conditioned action outcomes are available; own-query recall and source/query score maps across every decision are not.'},
        {'artifact':'oracle_role_refresh_interventions.csv','status':'available_bounded','reason':'Selected one-step role-targeted refreshes are compared to equal-budget random and initial-Fresh-attention controls; no simulator action is applied.'},
        {'artifact':'layerwise_hidden_state_metrics.csv','status':'unavailable','reason':'Full residual hidden-state sequence capture was not implemented.'},
        {'artifact':'source_and_layer_intervention_metrics.csv','status':'available_bounded' if layer_rows else 'unavailable','reason':'B2 current-Fresh-row injection and B4 hybrid-hidden recomputation were tested across selected 8-layer groups; B1 historical-source cleaning, B3 historical-source substitution, and multi-generation source-context correction remain unrun.'},
        {'artifact':'rolling_source_history_metrics.csv','status':'unavailable','reason':'The available dense matrix starts from a Fresh source; the sequential run records outcomes but not source-generation K/V decomposition.'},
        {'artifact':'attention_protection_overlap.csv','status':'available_bounded','reason':'Same current FG and streak mask are ranked by each condition previous attention and same-frame Fresh attention; selected-set and final-mask overlap are recorded for all sequential decisions.'},
        {'artifact':'attention_qk_counterfactual_metrics.csv','status':'available_bounded','reason':'Four Q/K combinations are available for selected fixed observations only.'},
        {'artifact':'sequential_attention_feedback_metrics.csv','status':'available_bounded','reason':'Two independent rolling-attention conditions were replayed across 12 threshold/scenario cells and 32 saved frames per cell.'},
        {'artifact':'teacher_forced_action_logits.csv','status':'unavailable','reason':'The recorded action comparison is free-running; common-prefix per-token logits and valid action-token-subset distributions were not captured.'},
        {'artifact':'cross_threshold_common_observation_replay.csv','status':'unavailable','reason':'Each threshold condition used its corresponding saved trajectory; no one observation sequence was evaluated under all thresholds.'},
        {'artifact':'matched_random_control_metrics.csv','status':'available_bounded','reason':'Role refresh has five equal-count random draws and a high-attention control for selected cells; earlier attention matrix has three matched draws.'},
        {'artifact':'visual_gallery/README.md','status':'available_bounded','reason':'Six RGB/role/reuse overlays are published; the complete requested query heatmaps, token-level layer-error maps, temporal and action-control visual suite is not available.'},
    ]
    write_csv(OUT/'diagnostic_data_gaps.csv',gaps)
    evidence_path=OUT/'hypothesis_evidence_summary.json'; evidence_obj=readj(evidence_path)
    evidence_obj.update({'status':'PARTIAL_DIAGNOSTIC','updated_unix':time.time(),
        'sequential_attention_rows':len(seq),'query_role_action_rows':len(role_rows),
        'bounded_query_action_summary':query_compact,'bounded_role_target_vs_controls':role_compact,
        'assessment':{
          'A':{'conclusion':'partially supported for query sensitivity and selected role exposure; action effect remains inconclusive',
             'finding':f'{len(query_summary)} selected query-conditioned actions and {len(role_rows)} total role/query/control actions were measured. Query/map changes can alter Fresh agreement, but sample-specific effects do not establish better task success.',
             'limitations':'fixture instance identities are absent from role labels; only selected one-step cells; no closed-loop query intervention.'},
          'B':{'conclusion':'partially supported by bounded layer-group counterfactuals; historical source-generation mechanism remains inconclusive',
             'finding':'age-zero recomputed K/V divergence grows with layer depth; selected B2/B4 interventions report group-specific action effects in source_and_layer_intervention_metrics.csv.',
             'limitations':'small selected-cell count; no residual hidden-state capture, B1 historical-source cleaning, B3 historical-source substitution, or multi-generation source-context decomposition.'},
          'C':{'conclusion':'attention score distortion observed; sequential Fresh-attention substitution did not show consistent benefit in the bounded sample',
             'finding':'372 paired decisions across six scenario cells per threshold; previous-Fresh-attention scenario-clustered translation-error intervals include zero at both thresholds.',
             'limitations':'threshold sequences are not cross-threshold matched; only free-running seven-token actions, no teacher-forced logits; no rollout success inference.'}}})
    evidence_path.write_text(json.dumps(evidence_obj,indent=2,sort_keys=True)+'\n')
    cfgp=OUT/'diagnostic_configuration.json';cfg=readj(cfgp)
    cfg.update({'status':'PARTIAL_DIAGNOSTIC','sequential_attention_protocol':{
        'cells':12,'saved_frames_per_cell':32,'conditions':['rolling_assembled_attention','rolling_previous_fresh_attention'],
        'paired_selective_decisions':summary['paired_step_count'],'same_observations_within_threshold':True,
        'same_observations_across_thresholds':False,'simulator_actions_applied':False},
        'query_role_action_protocol':{'scenario_cells':len({(r['task_id'],r['state_id'],r['threshold']) for r in role_rows}),
            'rows':len(role_rows),'random_control_seeds':[1729,2718,31415,57721,65537],
            'all_variants_branch_from_same_step0_fresh_cache':True,'simulator_actions_applied':False},
        'remaining_scientific_gaps':['teacher-forced action logits','B1 historical-source cleaning and B3 historical-source substitutions',
            'multi-generation source-context decomposition',
            'cross-threshold identical observation sequence','full visual suite']})
    cfgp.write_text(json.dumps(cfg,indent=2,sort_keys=True)+'\n')
    # Parent experiment addendum, idempotently replaced on reruns.
    if PARENT.exists():
        parent=PARENT.read_text().split(MARK)[0].rstrip()
        parent+=f"\n\n{MARK}\n\nThe mechanistic diagnosis is published as a **partial bounded investigation** at [`failure_diagnosis/DIAGNOSTIC_REPORT.md`](failure_diagnosis/DIAGNOSTIC_REPORT.md). It adds fixed-observation sequential attention decisions, exact protected-set accounting, selected query-conditioned and role-targeted interventions, and B2/B4 layer-group K/V counterfactuals. Fresh-attention substitution showed no consistent translation-error benefit across thresholds (scenario-clustered intervals include zero). The report documents unresolved B1/B3 historical-source tests, multi-generation source decomposition, teacher-forced logits and the remaining visual suite. No training, rollouts or production cache changes were made.\n"
        PARENT.write_text(parent)
    # SHA-256 inventory of compact publishable artifacts only.
    include=[OUT/'DIAGNOSTIC_REPORT.md',OUT/'README.md',OUT/'RUN_STATUS.json',OUT/'diagnostic_configuration.json',
        OUT/'artifact_inventory.json',OUT/'reconstruction_validation_corrected.json',OUT/'replay_determinism_validation.json',OUT/'summary.json',
        OUT/'rolling_dense_reference_validation.json',OUT/'diagnostic_frame_manifest.csv',OUT/'run_fingerprints.json',
        OUT/'common_sequence_replay_metrics.csv',OUT/'first_divergence_summary.csv',OUT/'sequential_attention_feedback_metrics.csv',
        OUT/'sequential_attention_feedback_summary.json',OUT/'oracle_role_refresh_interventions.csv',OUT/'effective_role_exposure.csv',
        OUT/'scenario_role_exposure_summary.csv',OUT/'transition_source_age_metrics.csv',OUT/'query_intervention_metrics.csv',
        OUT/'attention_intervention_metrics.csv',OUT/'attention_qk_counterfactual_metrics.csv',OUT/'attention_distortion_metrics.csv',OUT/'source_and_layer_intervention_metrics.csv',
        OUT/'layerwise_kv_error_metrics.csv',OUT/'recomputed_token_context_error.csv',OUT/'temporal_context_error_decomposition.csv',
        OUT/'rolling_dense_equivalence_metrics.csv',OUT/'hypothesis_evidence_summary.json',OUT/'diagnostic_data_gaps.csv',OUT/'attention_protection_overlap.csv',
        OUT/'visual_gallery/README.md',OUT/'visual_gallery/gallery_manifest.csv',PARENT]
    include += list((OUT/'figures').glob('*.png')) if (OUT/'figures').exists() else []
    include += list((OUT/'visual_gallery').glob('*.png')) if (OUT/'visual_gallery').exists() else []
    checks=[]
    for p in sorted(set(include)):
        if not p.is_file():continue
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(1<<20),b''):h.update(b)
        checks.append({'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':h.hexdigest()})
    (OUT/'artifact_checksums.json').write_text(json.dumps({'hash_algorithm':'sha256','files':checks,'created_unix':time.time()},indent=2,sort_keys=True)+'\n')
    print(json.dumps({'status':'PARTIAL_DIAGNOSTIC','sequential_rows':len(seq),'role_action_rows':len(role_rows),'checksum_files':len(checks),'report':str(report)},indent=2))

if __name__=='__main__':main()
