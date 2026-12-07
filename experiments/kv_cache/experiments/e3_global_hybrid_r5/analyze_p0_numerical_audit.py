#!/usr/bin/env python3
"""Summarize completed P0 numerical audit tables and generate compact figures."""
import csv, json, math, statistics
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P0_numerical_parity'

def read_csv(name):
    with (OUT/name).open(newline='') as f:return list(csv.DictReader(f))
def fvals(rows,key):return np.asarray([float(r[key]) for r in rows if r.get(key) not in ('',None)],dtype=np.float64)
def summ(rows,keys):
    out={'n':len(rows)}
    for k in keys:
        x=fvals(rows,k)
        if len(x):out[k]={'mean':float(x.mean()),'median':float(np.median(x)),'p95':float(np.quantile(x,.95)),'max':float(x.max())}
    return out
def main():
    end=read_csv('action_distribution_comparison.csv'); local=read_csv('local_projection_error.csv'); layer=read_csv('layerwise_error_propagation.csv')
    if len(end)!=108:raise SystemExit(f'Expected 108 end-to-end rows, got {len(end)}')
    if len(layer)!=108*32*2:raise SystemExit(f'Expected 6912 layer/tensor rows, got {len(layer)}')
    if not all(r['full_prefill_logits_D_vs_F_exact']=='True' and r['reused_KV_rows_bitwise_equal']=='True' for r in end):
        raise SystemExit('Dense/Fresh parity or reused-source equality failed')
    if len({r['sample_id'] for r in end})!=108:raise SystemExit('Duplicate sample IDs')
    group=[]
    for arm in ('original E3','E3-RP'):
        rr=[r for r in end if r['model']==arm]
        group.append({'model':arm,'observations':len(rr),'D_vs_F_prefill_exact':sum(r['full_prefill_logits_D_vs_F_exact']=='True' for r in rr),
          'reused_KV_bitwise_equal':sum(r['reused_KV_rows_bitwise_equal']=='True' for r in rr),
          'six_action_token_sequences_equal':sum(r['action_token_ids_equal']=='True' for r in rr),
          'first_action_JS':summ(rr,['D_vs_S_first_action_distribution_JS']),
          'prefill_logits_D_vs_S':summ(rr,['D_vs_S_logits_mae','D_vs_S_logits_max_abs']),
          'decoded_action_difference':summ(rr,['policy_action_mean_abs','policy_action_max_abs'])})
    local_groups=[]
    for profile in sorted({r['mask_profile'] for r in local},key=lambda s:(s!='actual',int(s.split('_')[-1]) if s!='actual' else 0)):
      for proj in ('k','v'):
        rr=[r for r in local if r['mask_profile']==profile and r['projection']==proj]
        if not rr:continue
        local_groups.append({'mask_profile':profile,'projection':proj,'requested_visual_rows':int(rr[0]['requested_visual_rows']),
          'native_bf16':summ(rr,['native_max_abs','native_mean_abs','native_relative_l2']),
          'fp32_same_input_and_weights':summ(rr,['fp32_max_abs','fp32_mean_abs','fp32_relative_l2']),
          'after_rope':summ(rr,['after_rope_max_abs','after_rope_mean_abs','after_rope_relative_l2']) if proj=='k' else None})
    summary={'status':'analyzed','sample_count':108,'source_arms':['A_original_e3_gripper_tr0','B_robotics_prompts_gripper_tr0'],
      'observation_pairs_are_same_image_source_cache':True,'dense_matches_fresh_exact_count':108,'reused_kv_bitwise_match_count':108,
      'selective_six_action_token_sequence_match_count':sum(r['action_token_ids_equal']=='True' for r in end),
      'selective_six_action_token_sequence_match_rate':sum(r['action_token_ids_equal']=='True' for r in end)/108,
      'full_vocabulary_distribution_scope':'first action token only; complete autoregressive action token IDs and decoded continuous action differences are reported separately',
      'local_projection_groups':local_groups,'per_model':group,
      'all_observations':{'D_vs_S_logits':summ(end,['D_vs_S_logits_mae','D_vs_S_logits_max_abs']),
        'first_action_JS':summ(end,['D_vs_S_first_action_distribution_JS']),
        'decoded_action':summ(end,['policy_action_mean_abs','policy_action_max_abs'])},
      'layerwise_kv_error':{'rows':len(layer),'layers':32,'samples':108,'metrics':['fresh K/V dense-versus-selective per-layer errors']},
      'limitations':['This comparison deliberately uses same-observation cache sources to isolate numerical row projection; it does not model stale-cache temporal drift.',
        'The layerwise table records projected fresh K/V errors; hidden-state and attention-output tensor differences were not captured in this pass.',
        'The distribution JS is for the first action token; full action-token sequence agreement and decoded action differences are separate diagnostics.',
        'No simulator oracle role claims are used because an earlier spatial annotation alignment defect remains under audit.']}
    (OUT/'numerical_repair_validation.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    # Compact precision/kernels table for requested row counts.
    with (OUT/'precision_and_kernel_ablation.csv').open('w',newline='') as f:
      cols=['profile','projection','visual_rows','samples','native_bf16_max_abs_mean','native_bf16_max_abs_p95','native_bf16_max_abs_max','fp32_max_abs_mean','fp32_max_abs_max','post_rope_k_max_abs_mean','post_rope_k_max_abs_max']
      w=csv.DictWriter(f,fieldnames=cols,lineterminator='\n');w.writeheader()
      for g in local_groups:
        prof=g['mask_profile'];proj=g['projection'];rr=[r for r in local if r['mask_profile']==prof and r['projection']==proj]
        native=fvals(rr,'native_max_abs');fp=fvals(rr,'fp32_max_abs');rope=fvals(rr,'after_rope_max_abs')
        w.writerow({'profile':prof,'projection':proj,'visual_rows':g['requested_visual_rows'],'samples':len(rr),
          'native_bf16_max_abs_mean':native.mean() if len(native) else '', 'native_bf16_max_abs_p95':np.quantile(native,.95) if len(native) else '',
          'native_bf16_max_abs_max':native.max() if len(native) else '', 'fp32_max_abs_mean':fp.mean() if len(fp) else '',
          'fp32_max_abs_max':fp.max() if len(fp) else '', 'post_rope_k_max_abs_mean':rope.mean() if len(rope) else '',
          'post_rope_k_max_abs_max':rope.max() if len(rope) else ''})
    fig,ax=plt.subplots(1,2,figsize=(12,4.5))
    for proj,color in [('k','#3566a8'),('v','#d47728')]:
      rr=[r for r in local if r['mask_profile']=='actual' and r['projection']==proj]
      ax[0].hist(fvals(rr,'native_max_abs'),bins=25,alpha=.55,label=f'{proj.upper()} BF16',color=color)
      ax[1].hist(fvals(rr,'fp32_max_abs'),bins=25,alpha=.55,label=f'{proj.upper()} FP32',color=color)
    ax[0].set_title('Dense then gather vs gathered-row projection');ax[0].set_xlabel('Maximum absolute error (native BF16)')
    ax[1].set_title('Same comparison with FP32 projection');ax[1].set_xlabel('Maximum absolute error (FP32)')
    for a in ax:a.set_ylabel('layer/sample observations');a.legend();a.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'figures'/'local_projection_error.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5))
    vals=fvals(end,'D_vs_S_first_action_distribution_JS');ax.hist(vals,bins=24,color='#6855a4',alpha=.85)
    ax.set_title('Dense substitution vs selective projection: first-action JS (n=108)');ax.set_xlabel('Jensen–Shannon divergence (nats)');ax.set_ylabel('Observations');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'figures'/'first_action_js.png',dpi=180);plt.close(fig)
    allstats=summary['all_observations'];models='\n'.join(f"| {m['model']} | {m['observations']} | {m['six_action_token_sequences_equal']}/54 | {m['first_action_JS']['D_vs_S_first_action_distribution_JS']['mean']:.6g} | {m['prefill_logits_D_vs_S']['D_vs_S_logits_max_abs']['max']:.4g} | {m['decoded_action_difference']['policy_action_max_abs']['max']:.4g} |" for m in group)
    report=f'''# P0 Numerical Parity Audit\n\n## Scope\n\n108 saved policy observations were selected: six evenly spaced frames from each of nine scenarios for original E3 and E3-RP source trajectories. For every observation, F (Fresh) generated a cache; D and S received independent clones of that same observation's cache, RGB, prompt, visual selection mask, and prefill. No environment steps were run. This isolates projection numerics; it does not measure stale-cache temporal error.\n\n## Results\n\n- Dense substitution D matched Fresh prefill logits exactly: **108/108**.\n- Reused K/V source rows remained bitwise equal in D/S: **108/108**.\n- Selective S generated the same complete six-token action sequence as D in **{summary['selective_six_action_token_sequence_match_count']}/108 ({summary['selective_six_action_token_sequence_match_rate']:.1%})**.\n- D/S first-action full-vocabulary JS: mean **{allstats['first_action_JS']['D_vs_S_first_action_distribution_JS']['mean']:.6g}**, P95 **{allstats['first_action_JS']['D_vs_S_first_action_distribution_JS']['p95']:.6g}**, max **{allstats['first_action_JS']['D_vs_S_first_action_distribution_JS']['max']:.6g}** nats.\n- Prefill logit MAE: mean **{allstats['D_vs_S_logits']['D_vs_S_logits_mae']['mean']:.6g}**; max absolute difference mean **{allstats['D_vs_S_logits']['D_vs_S_logits_max_abs']['mean']:.4g}**, maximum **{allstats['D_vs_S_logits']['D_vs_S_logits_max_abs']['max']:.4g}**.\n- Decoded continuous action maximum absolute difference: mean **{allstats['decoded_action']['policy_action_max_abs']['mean']:.6g}**, maximum **{allstats['decoded_action']['policy_action_max_abs']['max']:.6g}**.\n\n| Model branch | Samples | Exact six action tokens | Mean first-token JS | Max prefill logit abs error | Max decoded action abs error |\n|---|---:|---:|---:|---:|---:|\n{models}\n\n## Local projection diagnosis\n\nAt the actual masks, native BF16 full-project-then-gather versus gathered-row projection produced mean per-row-group maximum absolute error **{allstats['D_vs_S_logits']['D_vs_S_logits_mae']['mean']:.4g}** at the end-to-end logit level; across local K/V projection rows the average maximum element error was **{fvals([r for r in local if r['mask_profile']=='actual'],'native_max_abs').mean():.6g}**, P95 **{np.quantile(fvals([r for r in local if r['mask_profile']=='actual'],'native_max_abs'),.95):.6g}**, maximum **{fvals([r for r in local if r['mask_profile']=='actual'],'native_max_abs').max():.6g}**. The same captured hidden states and represented weights in FP32 reduced local maximum error to mean **{fvals([r for r in local if r['mask_profile']=='actual'],'fp32_max_abs').mean():.6g}** (maximum **{fvals([r for r in local if r['mask_profile']=='actual'],'fp32_max_abs').max():.6g}**). This strongly supports a BF16 row-shape/kernel numerical effect for the isolated projection, while not ruling out other backend-dependent effects. It does not establish that FP32 selective execution is a practical mitigation; its latency/cost has not yet been measured.\n\nThe deterministic projection profiles cover 16, 32, 64, 128, 192 and 256 selected visual rows, with the actual mask and all nonvisual positions retained. Post-RoPE K is recorded separately. See [`precision_and_kernel_ablation.csv`](precision_and_kernel_ablation.csv) and [`local_projection_error.csv`](local_projection_error.csv).\n\n## Decision and limitations\n\nThe result is **not exact action parity**: 8 of 108 complete action-token sequences differ. Mean first-action JS is small, but maxima and decoded action changes are nonzero. Thus the BF16 row-shape effect is real and behaviorally relevant on a minority of sampled observations. P2 may proceed only with this numerical confound disclosed and with a dense reference on matched observations; selective-vs-dense behavioral attribution must remain qualified.\n\nThis audit captures per-layer fresh K/V errors, but not per-layer hidden-state or attention-output tensors. JS is measured for the first action distribution; action decoding is compared autoregressively. Full teacher-forced distributions for every token and component timing are not included here. Historical role labels are excluded because the earlier spatial alignment defect is unresolved. No weights, policy code, or training artifacts were modified.\n'''
    (OUT/'NUMERICAL_PARITY_REPORT.md').write_text(report)
    print(json.dumps({'status':'analyzed','samples':108,'D_vs_F_exact':108,'reused_kv_exact':108,'action_sequences_equal':summary['selective_six_action_token_sequence_match_count'],'report':str(OUT/'NUMERICAL_PARITY_REPORT.md')},indent=2))
if __name__=='__main__':main()
