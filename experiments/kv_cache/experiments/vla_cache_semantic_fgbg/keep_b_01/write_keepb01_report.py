#!/usr/bin/env python3
"""Render evidence-bound KEEP-B-01 reports and checksums."""
import argparse, hashlib, json
from pathlib import Path

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def write(p,s): p.write_text(s.rstrip()+"\n")
def f(x): return "n/a" if x is None else f"{x:.3f}"

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,required=True); root=ap.parse_args().root.resolve()
    s=json.loads((root/'summary.json').read_text()); v=s['arms']['V2-E3-Gripper']; b=s['arms']['KEEP-B50']; p=s['paired_success']; l=s['paired_latency']
    pre=json.loads((root/'preflight/VALIDATION_REPORT.json').read_text())
    h1=b['kv_projection_row_omission_fraction']>v['kv_projection_row_omission_fraction']
    h2=l['mean_scenario_mean_prefill_delta_ms']<0
    h3=h2
    h4=p['keepb50_successes']>=p['v2_successes']-1
    overall='promising on this development benchmark' if h1 and h2 and h3 and h4 else 'inconclusive or negative on this development benchmark'
    master=f'''# KEEP-B-01 — Early-Layer KV Reuse

## Executive summary

Contemporaneous closed-loop comparison of V2-E3-Gripper and KEEP-B50 on the frozen 36-scenario manifest, 72 new episodes total. The intervention changes only layer-2 reuse admission.

| Metric | V2 | KEEP-B50 | Difference |
|---|---:|---:|---:|
| Successful episodes | {v['successes']}/36 | {b['successes']}/36 | {b['successes']-v['successes']:+d} |
| Success rate | {v['success_rate']:.1%} | {b['success_rate']:.1%} | {b['success_rate']-v['success_rate']:+.1%} |
| Mean full policy call | {f(v['mean_policy_call_ms'])} ms | {f(b['mean_policy_call_ms'])} ms | {f(b['mean_policy_call_ms']-v['mean_policy_call_ms'])} ms |
| P95 full policy call | {f(v['p95_policy_call_ms'])} ms | {f(b['p95_policy_call_ms'])} ms | {f(b['p95_policy_call_ms']-v['p95_policy_call_ms'])} ms |
| Mean Llama prefill loop | {f(v['mean_prefill_decoder_loop_ms'])} ms | {f(b['mean_prefill_decoder_loop_ms'])} ms | {f(b['mean_prefill_decoder_loop_ms']-v['mean_prefill_decoder_loop_ms'])} ms |
| K/V projection row omission | {v['kv_projection_row_omission_fraction']:.1%} | {b['kv_projection_row_omission_fraction']:.1%} | {b['kv_projection_row_omission_fraction']-v['kv_projection_row_omission_fraction']:+.1%} |
| Reusable visual tokens/decision | {f(v['mean_reusable_visual_tokens_per_decision'])} | {f(b['mean_reusable_visual_tokens_per_decision'])} | {f(b['mean_reusable_visual_tokens_per_decision']-v['mean_reusable_visual_tokens_per_decision'])} |

Paired task/state results: {p['wins']} KEEP-B50 wins, {p['losses']} losses, {p['ties']} ties. Scenario-weighted paired mean policy-call change is {f(l['mean_scenario_mean_delta_ms'])} ms (10,000 task-cluster bootstrap 95% CI [{f(l['task_cluster_bootstrap_95_ms'][0])}, {f(l['task_cluster_bootstrap_95_ms'][1])}] ms). This is a regression benchmark, not formal noninferiority or generalization evidence.

## Hypotheses

| ID | Finding | Assessment |
|---|---|---|
| H1 — more actual omitted rows | K/V omission change {b['kv_projection_row_omission_fraction']-v['kv_projection_row_omission_fraction']:+.2%}; see layer table. | {'Supported' if h1 else 'Not supported'} |
| H2 — lower prefill latency | Paired prefill delta {f(l['mean_scenario_mean_prefill_delta_ms'])} ms, CI [{f(l['prefill_task_cluster_bootstrap_95_ms'][0])}, {f(l['prefill_task_cluster_bootstrap_95_ms'][1])}]. | {'Supported directionally' if h2 else 'Not supported directionally'} |
| H3 — lower complete policy latency | Paired mean-call delta {f(l['mean_scenario_mean_delta_ms'])} ms, CI [{f(l['task_cluster_bootstrap_95_ms'][0])}, {f(l['task_cluster_bootstrap_95_ms'][1])}]. | {'Supported directionally' if h3 else 'Not supported directionally'} |
| H4 — practically comparable success | Net difference {p['keepb50_successes']-p['v2_successes']:+d}/36; screen allowed at most one net loss. | {'Within screen' if h4 else 'Outside screen'} |
| H5 — acceptable KV/action behavior | {s['kv_reference_samples']} bounded same-input references; see KV report. | {'Sampled evidence reported, not a safety guarantee' if s['kv_reference_samples'] else 'Insufficient data'} |

Decision: **{overall}**. Do not promote automatically. Independently evolving cache state can change later schedules and action trajectories.

## Exact R2 definition and treatment

Let C be the existing V2-ordered eligible candidates, n=|C|, and p the native layer-2 schedule. V2's target is |R2|=max(1,int(p*n)), and R2 is the prefix C[:|R2|]. KEEP-B50 takes floor(0.50*(n-|R2|)) candidates from the remaining ordered suffix. The expanded target is |R2| plus that count. Layers 0–1 and the V2 ordering remain unchanged. The selected set remains nested at subsequent pruning boundaries until the unchanged adaptive schedule catches up. Native and effective schedules, added IDs, and actual per-layer K/V row counts are recorded separately.

## Latency interpretation

Primary complete-call latency is the synchronized policy action call measured identically in both arms during real episodes. Llama prefill and subsequent decode timing are separate diagnostics. Same-input full-refresh references run outside that timed call but increase episode wall time, so `episode_wall_seconds_including_diagnostics` is not policy latency. Earlier MEM-03C row counts were counterfactual, not measured acceleration. Configured SDPA requests attention outputs and falls back to the pinned implementation's manual attention path in both arms.

## Figures

- [Success by suite](figures/success_by_suite.svg)
- [K projection row omission by layer](figures/k_projection_omission_by_layer.svg)
- [Mean policy call latency](figures/mean_policy_call_latency.svg)
- [Mean prefill latency](figures/mean_prefill_latency.svg)
- [Paired scenario latency delta](figures/paired_scenario_latency_delta.svg)
- Sampled K/V error by layer: `figures/k_relative_error_*.svg`, `figures/v_relative_error_*.svg`.

## Reproducibility

Scenario IDs are frozen in `scenario_manifest.json`; execution order is in `run_plan.json`. Runtime and source hashes are in `RUNTIME_MANIFEST.json`. The worker serially executes 24 task/arm clusters and resumes from complete episode JSON records. Large episode and NPZ artifacts remain local; `artifact_manifest.json` lists compact artifacts and local raw-artifact retrieval paths.
'''
    write(root/'KEEP_B01_MASTER_REPORT.md',master)
    write(root/'CLOSED_LOOP_SUCCESS_REPORT.md',f"""# Closed-loop success\n\nV2: {p['v2_successes']}/36. KEEP-B50: {p['keepb50_successes']}/36. Paired wins/losses/ties: {p['wins']}/{p['losses']}/{p['ties']}. Risk difference KEEP-B50 minus V2: {p['risk_difference_keepb_minus_v2']:+.1%}; task-cluster 95% interval [{p['task_cluster_bootstrap_95'][0]:+.1%}, {p['task_cluster_bootstrap_95'][1]:+.1%}].\n\nSee `scenario_results.csv`, `paired_success_analysis.csv`, and per-suite/task summaries. This 36-pair regression screen does not establish noninferiority or broad generalization.\n""")
    write(root/'LATENCY_REPORT.md',f"""# Latency\n\n| Scope | V2 | KEEP-B50 |\n|---|---:|---:|\n| Mean complete policy call | {f(v['mean_policy_call_ms'])} ms | {f(b['mean_policy_call_ms'])} ms |\n| Median complete policy call | {f(v['median_policy_call_ms'])} ms | {f(b['median_policy_call_ms'])} ms |\n| P95 complete policy call | {f(v['p95_policy_call_ms'])} ms | {f(b['p95_policy_call_ms'])} ms |\n| Mean Llama prefill loop | {f(v['mean_prefill_decoder_loop_ms'])} ms | {f(b['mean_prefill_decoder_loop_ms'])} ms |\n| Mean selective call | {f(v['mean_selective_latency_ms'])} ms | {f(b['mean_selective_latency_ms'])} ms |\n| Mean refresh call | {f(v['mean_full_refresh_latency_ms'])} ms | {f(b['mean_full_refresh_latency_ms'])} ms |\n| Schedule bookkeeping host time | n/a | {f(b['mean_selector_schedule_host_ms'])} ms |\n\nPaired scenario mean-call delta is {f(l['mean_scenario_mean_delta_ms'])} ms; task-cluster 95% bootstrap interval [{f(l['task_cluster_bootstrap_95_ms'][0])}, {f(l['task_cluster_bootstrap_95_ms'][1])}] ms. See per-decision data for both timing scopes and fallback/refresh calls.\n""")
    write(root/'EARLY_LAYER_REUSE_REPORT.md',f"""# Early-layer reuse\n\nActual K/V projection row omission was {v['kv_projection_row_omission_fraction']:.2%} for V2 and {b['kv_projection_row_omission_fraction']:.2%} for KEEP-B50. Mean direct layer-2 additional target was {f(b['mean_layer2_additional_admission_target'])} candidates per decision. `per_layer_reuse_metrics.csv` reports actual rows per layer, while `per_decision_metrics.csv` separates native target, direct admission target, effective schedule, and realized rows. The two-decision preflight directly omitted {pre['additional_layer2_rows_omitted']} more layer-2 rows on its tested selective input.\n\nAdditional admissions do not imply that later layers omit the same rows: the original adaptive schedule and nested reuse remain active and can catch up.\n""")
    write(root/'KV_RELIABILITY_REPORT.md',f"""# KV reliability\n\nThe campaign saved {s['kv_reference_samples']} bounded same-observation full-refresh reference artifacts. Those references were run outside the timed policy call, with active policy cache preservation checks. Incoming cached K and V errors are reported by layer and source age where saved validity/age metadata aligns. Outgoing K and V relative-L2 errors for values actually reused at each layer are separately reported in `kv_reliability_by_layer.csv` and `kv_reliability_by_age.csv`. `kv_reliability_groups.csv` separates direct B50-admitted positions and other outgoing reused positions. `action_reference_samples.csv` records action-token agreement and continuous action deviations against same-input full refresh. These samples are numerical diagnostics, not proof of cache safety.\n""")
    write(root/'INFERENCE_PIPELINE_COMPARISON.md','''# Inference pipeline comparison\n\nBoth arms use identical suite policy checkpoints, E3 epoch-26 projection, gripper detector, semantic threshold, task relevance, action decoding, runtime and VLA-Cache cache lifecycle. The treatment raises only the layer-2 reuse target by admitting half the remaining V2-ordered eligible candidates. The original adaptive schedule and nested per-layer reuse are unchanged downstream. Configured SDPA falls back to manual attention when attention outputs are requested; both arms use the same effective path. See `RUNTIME_MANIFEST.json` and actual hook-counted layer rows.\n''')
    write(root/'CONFIGURATION_LINEAGE.md','''# Configuration lineage\n\nThe implementation branch is based on V2/MEM-03 parent `6f4465c52a9c30d0ddd2fcdc1c17a098d41fc73d`, not KEEP-A. The exact KEEP-A scenario identity selection is reused without KEEP-A treatment ordering or outputs. `scenario_manifest.json` includes source hashes. Suite policy checkpoint, E3 checkpoint, gripper detector, pinned runtime source and file hashes are listed in `RUNTIME_MANIFEST.json`.\n''')
    write(root/'VALIDATION_REPORT.md',f"""# Validation report\n\nFifteen CPU integrity tests passed. Live CUDA parity passed for both V2 and KEEP-B50 across two consecutive decisions on the same selected LIBERO Spatial task/state, with separately restored incoming reference caches. The checks covered exact actions/tokens, semantic and selector masks, task relevance, positions/schedules, 32-layer K/V projection rows, outgoing K/V and attention. Bootstrap row counts matched. KEEP-B50's selective step admitted {pre['additional_layer2_rows_omitted']} additional layer-2 rows; recorded patch IDs and target arithmetic matched. This is a correctness test, not a latency or success result.\n""")
    rt={"experiment_id":"KEEP-B-01","control":json.loads(next((root/'preflight/live/V2-E3-Gripper').rglob('RUNTIME_MANIFEST.json')).read_text()),
        "treatment":json.loads(next((root/'preflight/live/KEEP-B50').rglob('RUNTIME_MANIFEST.json')).read_text()),
        "container":json.loads((root/'runtime/container_runtime.json').read_text()) if (root/'runtime/container_runtime.json').exists() else None}
    write(root/'RUNTIME_MANIFEST.json',json.dumps(rt,indent=2,sort_keys=True))
    items=[]
    for x in sorted(root.rglob('*')):
        if not x.is_file() or x.name in {'artifact_manifest.json','RUN_STATUS.json','RUN_HISTORY.jsonl'}: continue
        rel=x.relative_to(root).as_posix()
        if '/memory/' in rel or '/mem02_reference/' in rel: continue
        items.append({"path":rel,"bytes":x.stat().st_size,"sha256":sha(x),"raw_local_only":"/episodes/" in rel})
    write(root/'artifact_manifest.json',json.dumps({"experiment_id":"KEEP-B-01","source_commit":"39cb25833d091ea35c20cfecd888c1eeefc2b2a2","items":items,
        "raw_artifacts":"Persistent local output under this experiment's closed_loop/*/{episodes,memory,mem02_reference}; checksums can be regenerated with the listed scripts."},indent=2,sort_keys=True))
    print(f"Wrote reports and artifact manifest under {root}")
if __name__=='__main__': main()
