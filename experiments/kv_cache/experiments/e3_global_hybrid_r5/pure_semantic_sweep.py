#!/usr/bin/env python3
"""Resumable E3 Global BG-streak-5 sweep with task relevance disabled."""
from __future__ import annotations

import csv, fcntl, hashlib, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path('/opt/openvla/cache/worktrees/trackb-dense-grounding-v2')
PARENT = REPO / 'experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5'
OUT = PARENT / 'bg_streak5/threshold_sweep_no_task_relevance'
DIAGNOSTICS = OUT / 'diagnostic_records'
THRESHOLDS = (0.430, 0.450, 0.475, 0.500)
SCENARIOS = [(t, s) for t in (4, 5, 7) for s in (0, 1, 2)]


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, sort_keys=True, default=str); f.write('\n')
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader(); w.writerows(rows); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def sha(path: Path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''): h.update(block)
    return h.hexdigest()


def preflight_cpu():
    """Validate selection invariants independent of the model/GPU."""
    import numpy as np
    sys.path.insert(0, str(HERE))
    import e3_bg_streak5 as runner
    results = []
    for tau in THRESHOLDS:
        scores = np.full((2, 256), 0.1, np.float32)
        scores[0, 0] = np.float32(tau + 0.001)
        streak = np.zeros(256, np.int16); streak[1] = 3; streak[2] = 4
        runner.THRESHOLD = tau; runner.TASK_RELEVANCE_ENABLED = False
        fg, bg, current, due, fresh, reuse, after = runner.pure_semantic_streak_mask(scores, tau, streak)
        assert fg[0] and not fg[1] and not bool(bg.all())
        assert current[1] == 4 and not due[1] and current[2] == 5 and due[2]
        assert fresh[0] and fresh[2] and np.array_equal(reuse, ~fresh)
        assert after[2] == 0 and after[1] == 4 and after[0] == 0
        for st in (0, 1, 2, 3, 4, 5):
            synthetic = np.full((1, 256), 0.1, np.float32); prior = np.full(256, st, np.int16)
            f, b, n, d, fr, re, af = runner.pure_semantic_streak_mask(synthetic, tau, prior)
            assert not f.any() and b.all() and d.all() == (st >= 4)
            assert np.array_equal(fr, d) and np.array_equal(re, ~d)
        results.append({'threshold': tau, 'classification': 'passed', 'bg_streak_increment_reset': 'passed',
                        'attention_protection': 'disabled; exact mask is FG OR streak_due'})
    return results


def write_preflight(smoke_dir: Path):
    import numpy as np
    result = {'status': 'passed', 'thresholds': list(THRESHOLDS), 'cpu_selection_checks': preflight_cpu(),
              'scenarios': [{'task_id': t, 'state_id': s} for t, s in SCENARIOS],
              'seed': 7, 'settling_actions': 10, 'horizon': 220,
              'task_relevance_enabled': False, 'gripper_protection': False,
              'e3_checkpoint_sha256': '7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4',
              'clip_checkpoint_sha256': '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f',
              'openvla_revision': '962318cec55ac10993ff0f5f43eda9a270b4c873',
              'semantic_query_source': 'unchanged existing run.py query_manifest() and instruction_phrases(); no query additions',
              'dense_reference': 'existing rolling_dense_reference_validation.json and rolling_dense_equivalence_metrics.csv; projection/cache merge implementation unchanged',
              'smoke_result_path': str(smoke_dir / 'smoke_validation.json')}
    smoke_path = smoke_dir / 'smoke_validation.json'
    if not smoke_path.exists(): raise FileNotFoundError(smoke_path)
    smoke = json.loads(smoke_path.read_text())
    if smoke.get('status') != 'passed' or smoke.get('task_relevance_enabled') is not False:
        raise RuntimeError(f'Pure-semantic CUDA smoke failed: {smoke}')
    if any(smoke.get('attention_protected_counts', [1])):
        raise RuntimeError('Smoke has nonzero attention-protected tokens')
    if len(smoke.get('k_projection_rows_skipped', [])) != 6 or smoke['k_projection_rows_skipped'] != smoke['v_projection_rows_skipped']:
        raise RuntimeError('Smoke did not verify K and V row-skipping parity')
    if smoke['k_projection_rows_skipped'][0] != 0 or any(x < 0 for x in smoke['k_projection_rows_skipped']):
        raise RuntimeError('Smoke initial-refresh projection count invalid')
    historical = json.loads((PARENT / 'bg_streak5/threshold_sweep/threshold_0p430/episodes/task4_state0.json').read_text())
    historical_ids = historical['records'][0]['action_token_ids']
    result['initial_action_parity'] = {'scenario': 'task4/state0', 'historical_configuration': 'threshold 0.430, task relevance enabled',
        'token_ids_exact': smoke['initial_action_token_ids'] == historical_ids,
        'current_action_token_ids': smoke['initial_action_token_ids'], 'historical_action_token_ids': historical_ids}
    if not result['initial_action_parity']['token_ids_exact']:
        raise RuntimeError('Initial full-refresh action tokens differ from the saved Fresh-compatible historical step')
    historic_csv=PARENT/'bg_streak5/threshold_sweep/threshold_summary.csv'
    historic_rows={round(float(r['threshold']),3):r for r in csv.DictReader(historic_csv.open())
                   if r.get('threshold') not in ('','None')}
    checked=[]
    for tau in THRESHOLDS:
        published=historic_rows.get(round(tau,3))
        summary=json.loads((PARENT/f"bg_streak5/threshold_sweep/threshold_{tau:.3f}".replace('.', 'p')/'summary.json').read_text())
        if published is None or int(published['successes']) != int(summary['successes']) or not np.isclose(float(published['reuse_coverage_all_decisions']),float(summary['actual_reuse_coverage_all_decisions']),rtol=0,atol=1e-12):
            raise RuntimeError(f'Historical threshold comparison row failed verification for {tau}')
        checked.append({'threshold':tau,'successes':int(published['successes']),
                        'reuse_coverage':float(published['reuse_coverage_all_decisions']),
                        'mean_policy_latency_ms':float(published['mean_policy_latency_ms']),
                        'matched_threshold_summary_json':True})
    result['historical_task_relevance_results_verified_from_published_csv']=checked
    old_dense = PARENT / 'failure_diagnosis/rolling_dense_reference_validation.json'
    result['dense_reference_path'] = str(old_dense)
    if not old_dense.exists(): raise FileNotFoundError(old_dense)
    dense = json.loads(old_dense.read_text())
    result['dense_reference_validation_status'] = dense.get('status', 'validated artifact present')
    result['dense_reference_sha256'] = sha(old_dense)
    result['smoke'] = smoke
    checkpoint=Path('/opt/openvla/cache/datasets/trackb_talk2dino_openvla_e3_libero_expanded/checkpoints/best_development.pt')
    if sha(checkpoint) != result['e3_checkpoint_sha256']:
        raise RuntimeError('E3 checkpoint SHA does not match the frozen epoch-26 checkpoint')
    import torch
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    result['e3_checkpoint_epoch']=int(payload.get('epoch',-1))
    if result['e3_checkpoint_epoch'] != 26: raise RuntimeError(f"Expected epoch 26 checkpoint, got {result['e3_checkpoint_epoch']}")
    del payload
    result['configuration_fingerprint_inputs'] = {'runner_sha256': sha(HERE / 'e3_bg_streak5.py'),
        'rolling_kv_skip_sha256': sha(REPO / 'experiments/kv_cache/experiments/adaptive_hybrid_kv_runner.py'),
        'query_provider_sha256': sha(HERE/'run.py'),
        'instruction_phrase_provider_sha256': sha(REPO/'experiments/kv_cache/experiments/trackb_talk2dino_siglip/transfer_validation/libero_demo_ground_truth.py')}
    atomic_json(OUT / 'preflight_validation.json', result)
    return result


def _percentile(values, q):
    import numpy as np
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if values else None


def _metric_row(ep, tau):
    import numpy as np
    rec = ep['records']; decision_count = len(rec)
    selective = [r for r in rec if r['refresh_reason'] == 'per_token_selective_rolling']
    episodes_dir = OUT / f'tau_{tau:.3f}'.replace('.', 'p') / 'episodes'
    diagdir = DIAGNOSTICS / f'tau_{tau:.3f}'.replace('.', 'p') / f"task{ep['task_id']}_state{ep['state_id']}"
    transitions_fg_bg_reused = 0; valid_pairs = 0
    try:
        for i in range(1, decision_count):
            import numpy as np
            with np.load(diagdir / f'decision_{i-1:04d}.npz', allow_pickle=False) as prev, np.load(diagdir / f'decision_{i:04d}.npz', allow_pickle=False) as cur:
                transitions_fg_bg_reused += int(np.sum(prev['semantic_fg'] & cur['semantic_bg'] & cur['reuse_mask']))
                valid_pairs += 1
    except FileNotFoundError:
        transitions_fg_bg_reused = None
    return {'configuration': 'pure_semantic_bg_streak5', 'threshold': tau, 'task_id': ep['task_id'], 'state_id': ep['state_id'],
        'success': bool(ep['success']), 'steps': int(ep['steps']), 'termination': ep['termination'], 'policy_decisions': decision_count,
        'mean_semantic_fg_patches': float(np.mean([r['semantic_fg_count'] for r in rec])),
        'mean_semantic_fg_coverage': float(np.mean([r['semantic_fg_count'] / 256 for r in rec])),
        'mean_semantic_bg_coverage': float(np.mean([1-r['semantic_fg_count'] / 256 for r in rec])),
        'mean_streak_refresh_patches': float(np.mean([r['bg_streak_refresh_count'] for r in rec])),
        'mean_recomputed_patches': float(np.mean([r['fresh_union_count'] for r in rec])),
        'mean_reused_patches_all_decisions': float(np.mean([r['actual_reused_tokens'] for r in rec])),
        'effective_reuse_all_decisions': float(np.mean([r['actual_reuse_coverage'] for r in rec])),
        'effective_reuse_selective_decisions': float(np.mean([r['actual_reuse_coverage'] for r in selective])) if selective else 0.0,
        'actual_K_projection_rows_skipped': int(sum(r['k_projection_rows_skipped'] for r in rec)),
        'actual_V_projection_rows_skipped': int(sum(r['v_projection_rows_skipped'] for r in rec)),
        'attention_protected_tokens': int(sum(r['attention_protected_count'] for r in rec)),
        'fg_to_bg_transitions_followed_by_reuse': transitions_fg_bg_reused,
        'temporal_pairs_available': valid_pairs,
        'mean_token_age': float(np.mean([r['token_age_mean'] for r in rec])), 'max_token_age': int(max(r['token_age_max'] for r in rec)),
        'mean_latency_ms': float(np.mean([r['policy_latency_ms'] for r in rec])),
        'median_latency_ms': float(np.median([r['policy_latency_ms'] for r in rec])),
        'p95_latency_ms': _percentile([r['policy_latency_ms'] for r in rec], 95),
        'initial_full_refresh_latency_ms': float(rec[0]['policy_latency_ms']),
        'mean_selective_latency_ms': float(np.mean([r['policy_latency_ms'] for r in selective])) if selective else None,
        'total_episode_inference_time_ms': float(sum(r['policy_latency_ms'] for r in rec)),
        'peak_gpu_memory_bytes': int(max(r.get('peak_gpu_memory_bytes', 0) or 0 for r in rec)),
        'run_fingerprint': ep['run_fingerprint']}


def historical_path_for(tau, task_id, state_id):
    return PARENT/'bg_streak5/threshold_sweep'/f"threshold_{tau:.3f}".replace('.', 'p')/'episodes'/f'task{task_id}_state{state_id}.json'


def finalize():
    import numpy as np
    per_scenario=[]; per_decision=[]; skip=[]; initial_parity=[]; age_hist_by_threshold={}
    keep=('episode_id','task_id','state_id','step','threshold','refresh_reason','semantic_fg_count','attention_protected_count',
          'bg_streak_refresh_count','fresh_union_count','actual_reused_tokens','actual_reuse_coverage',
          'k_projection_rows_skipped','v_projection_rows_skipped','token_age_mean','token_age_max',
          'policy_latency_ms','attention_capture_ms','peak_gpu_memory_bytes','diagnostic_artifact','policy_rgb_sha256',
          'pre_action_sim_state_sha256','diagnostic_artifact_sha256')
    for tau in THRESHOLDS:
        child=OUT / f'tau_{tau:.3f}'.replace('.', 'p')
        sm=json.loads((child/'summary.json').read_text())
        cfg=json.loads((child/'configuration.json').read_text())
        if sm.get('status')!='complete' or cfg.get('task_relevance_enabled') is not False or cfg.get('gripper_protection')!='disabled':
            raise RuntimeError(f'Invalid or incomplete pure-semantic result at {tau}: {sm.get("status")}/{cfg.get("task_relevance_enabled")}')
        if float(cfg['threshold']) != tau or float(sm['threshold']) != tau:
            raise RuntimeError(f'Threshold mismatch at {tau}')
        eps=[]
        age_hist={}
        for t,s in SCENARIOS:
            ep=json.loads((child/'episodes'/f'task{t}_state{s}.json').read_text())
            if ep.get('status')!='complete' or ep.get('run_fingerprint')!=sm['run_fingerprint']:
                raise RuntimeError(f'Bad episode result: {tau} task{t}/state{s}')
            if any(r['attention_protected_count'] != 0 or r['task_relevance_enabled'] is not False for r in ep['records']):
                raise RuntimeError(f'Attention protection not disabled: {tau} task{t}/state{s}')
            if any(r['k_projection_rows_skipped'] != r['v_projection_rows_skipped'] for r in ep['records']):
                raise RuntimeError(f'K/V projection skip mismatch: {tau} task{t}/state{s}')
            old_ep=json.loads((historical_path_for(tau,t,s)).read_text())
            same=(ep['records'][0]['action_token_ids']==old_ep['records'][0]['action_token_ids'])
            initial_parity.append({'threshold':tau,'task_id':t,'state_id':s,'initial_action_token_ids_exact':same})
            if not same:
                raise RuntimeError(f'Initial full-refresh action tokens differ from historical Fresh-compatible run: tau={tau}, task{t}/state{s}')
            eps.append(ep)
            row=_metric_row(ep,tau); per_scenario.append(row)
            for decision in ep['records']:
                artifact=Path(decision['diagnostic_artifact'])
                with np.load(artifact,allow_pickle=False) as z:
                    ages=np.asarray(z['token_age'],dtype=np.int16)
                values,counts=np.unique(ages,return_counts=True)
                for age,count in zip(values,counts): age_hist[int(age)]=age_hist.get(int(age),0)+int(count)
            skip.append({'threshold':tau,'task_id':t,'state_id':s,'K_rows_skipped':row['actual_K_projection_rows_skipped'],
                         'V_rows_skipped':row['actual_V_projection_rows_skipped'],'attention_protected_tokens':0,
                         'decisions':row['policy_decisions']})
        per_decision.extend([{k:r.get(k) for k in keep} for ep in eps for r in ep['records']])
        age_hist_by_threshold[tau]=age_hist
    write_csv(OUT/'per_scenario_metrics.csv',per_scenario)
    write_csv(OUT/'per_decision_metrics.csv',per_decision)
    write_csv(OUT/'projection_skip_metrics.csv',skip)
    age_rows=[]
    for tau,hist in age_hist_by_threshold.items():
        total=sum(hist.values())
        age_rows.extend({'threshold':tau,'source_age_steps':age,'visual_token_observations':count,
                         'fraction_of_all_token_observations':count/total} for age,count in sorted(hist.items()))
    write_csv(OUT/'source_age_distribution.csv',age_rows)
    write_csv(OUT/'initial_action_parity.csv',initial_parity)

    historical_root=PARENT/'bg_streak5/threshold_sweep'
    historical=[]; comparisons=[]
    for tau in THRESHOLDS:
        old=json.loads((historical_root/f'threshold_{tau:.3f}'.replace('.', 'p')/'summary.json').read_text())
        new=[r for r in per_scenario if r['threshold']==tau]
        old_by={(int(x['task_id']),int(x['state_id'])):x for x in old['scenario_results']}
        new_by={(int(x['task_id']),int(x['state_id'])):x for x in new}
        for t,s in SCENARIOS:
            a=old_by[t,s]; b=new_by[t,s]
            latency_old=float(a['mean_latency_ms']); latency_new=float(b['mean_latency_ms'])
            comparisons.append({'threshold':tau,'task_id':t,'state_id':s,
              'success_with_task_relevance':bool(a['success']),'success_without_task_relevance':bool(b['success']),
              'outcome_change':('recovered' if b['success'] and not a['success'] else 'lost' if a['success'] and not b['success'] else 'same'),
              'steps_with_task_relevance':int(a['steps']),'steps_without_task_relevance':int(b['steps']),
              'reuse_with_task_relevance':float(a['reuse_coverage_all_decisions']),
              'reuse_without_task_relevance':float(b['effective_reuse_all_decisions']),
              'reuse_gain':float(b['effective_reuse_all_decisions']-a['reuse_coverage_all_decisions']),
              'latency_with_task_relevance_ms':latency_old,'latency_without_task_relevance_ms':latency_new,
              'latency_difference_ms':latency_new-latency_old,
              'historical_protocol_note':'scenario matched; separate closed-loop trajectories and timing runs'})
        historical.append({'threshold':tau,'successes_with_task_relevance':old['successes'],
            'reuse_with_task_relevance':old['actual_reuse_coverage_all_decisions'],
            'mean_latency_with_task_relevance_ms':old['mean_policy_latency_ms'],
            'mean_semantic_fg_patches':old['mean_semantic_fg_per_decision'],
            'successes_without_task_relevance':sum(r['success'] for r in new),
            'reuse_without_task_relevance':float(np.mean([r['effective_reuse_all_decisions'] for r in new])),
            'mean_latency_without_task_relevance_ms':float(np.mean([r['mean_latency_ms'] for r in new])),
            'reuse_gain':float(np.mean([r['effective_reuse_all_decisions'] for r in new])-old['actual_reuse_coverage_all_decisions']),
            'mean_latency_difference_ms':float(np.mean([r['mean_latency_ms'] for r in new])-old['mean_policy_latency_ms']),
            'mean_semantic_fg_patches_without_task_relevance':float(np.mean([r['semantic_fg_count'] for r in per_decision if float(r['threshold'])==tau])),
            'mean_semantic_fg_coverage_without_task_relevance':float(np.mean([r['semantic_fg_count']/256 for r in per_decision if float(r['threshold'])==tau])),
            'mean_semantic_bg_coverage_without_task_relevance':float(np.mean([1-r['semantic_fg_count']/256 for r in per_decision if float(r['threshold'])==tau])),
            'mean_streak_refreshes_without_task_relevance':float(np.mean([r['bg_streak_refresh_count'] for r in per_decision if float(r['threshold'])==tau])),
            'actual_K_rows_skipped_without_task_relevance':int(sum(r['actual_K_projection_rows_skipped'] for r in new)),
            'actual_V_rows_skipped_without_task_relevance':int(sum(r['actual_V_projection_rows_skipped'] for r in new)),
            'same_success_scenarios':sum(r['outcome_change']=='same' for r in comparisons if r['threshold']==tau),
            'recovered_scenarios':sum(r['outcome_change']=='recovered' for r in comparisons if r['threshold']==tau),
            'lost_scenarios':sum(r['outcome_change']=='lost' for r in comparisons if r['threshold']==tau)})
    write_csv(OUT/'task_relevance_comparison.csv',comparisons)
    write_csv(OUT/'threshold_summary.csv',historical)
    summary_json={'status':'complete','thresholds':historical,'scenario_count_per_threshold':9,
        'episode_count':len(per_scenario),'decision_count':len(per_decision),
        'initial_action_token_parity_count':sum(bool(r['initial_action_token_ids_exact']) for r in initial_parity),
        'projection_skip_rows':len(skip),'attention_protected_token_total':int(sum(r['attention_protected_tokens'] for r in skip)),
        'diagnostic_artifact_count':len(per_decision),'diagnostic_artifact_root':str(DIAGNOSTICS),
        'per_decision_artifact_hashes':'per_decision_metrics.csv columns policy_rgb_sha256, pre_action_sim_state_sha256 and diagnostic_artifact_sha256',
        'note':'Nine-cell regression matrix; no independent generalization claim.'}
    atomic_json(OUT/'summary.json',summary_json)
    all_latency=[r['policy_latency_ms'] for r in per_decision]
    latency={'pure_semantic':{'mean_ms':float(np.mean(all_latency)),'median_ms':float(np.median(all_latency)),
      'p95_ms':_percentile(all_latency,95),'initial_full_refresh_mean_ms':float(np.mean([r['initial_full_refresh_latency_ms'] for r in per_scenario])),
      'selective_decision_mean_ms':float(np.mean([r['policy_latency_ms'] for r in per_decision if r['refresh_reason']=='per_token_selective_rolling'])),
      'episode_inference_time_total_ms':float(sum(r['total_episode_inference_time_ms'] for r in per_scenario)),
      'attention_sidecar_or_ranking_ms':0.0,'peak_gpu_memory_bytes':None},
      'historical_task_relevance_protocol':'latency_difference_scenario_mean_in_task_relevance_comparison.csv',
      'interpretation':'Instrumentation timing from separate runs, not a perfectly contemporaneous benchmark; no latency-savings claim from projection row counts.'}
    latency['pure_semantic']['peak_gpu_memory_bytes']=max((r['peak_gpu_memory_bytes'] for r in per_scenario),default=0)
    atomic_json(OUT/'latency_metrics.json',latency)

    config={'experiment':'E3 Global BG-streak-5 pure semantic threshold sweep','thresholds':list(THRESHOLDS),
      'task_relevance':'disabled; no attention sidecar, ranking, or selection; protected-token count must remain zero',
      'gripper_protection':'disabled','semantic_query_manifest':'existing E3 instruction-derived query manifest; unchanged',
      'model':'E3 Expanded epoch-26 projection and adapted DINOv2 block 24; CLIP frozen; OpenVLA LIBERO Spatial policy frozen',
      'scoring':'max over existing query maps; each query score is sigmoid(cosine); classify FG iff score >= threshold',
      'mask':'fresh = FG OR BG streak due; BG streak increments on current BG, resets on FG or actual recomputation; reuse = complement',
      'bg_streak_limit':5,'cache':'existing rolling per-token K/V; latest computed source retained; identical mask for all 32 layers',
      'kv_projection':'full Q, actual K/V selected-row projection skipping; normal SDPA self-attention unchanged',
      'tasks':[4,5,7],'states':[0,1,2],'seed':7,'settling_actions':10,'horizon':220,
      'attention_budget':0,'preflight':'preflight_validation.json','parent_experiment_fingerprint':'fc18cd20705e9125ff86c305f836e7ff3d4ee348a64561b8cb359cd3529c5aed',
      'caveat':'Nine regression scenarios per threshold; historical comparison runs are not contemporaneous controls.'}
    atomic_json(OUT/'experiment_configuration.json',config)
    build_report(historical,per_scenario,comparisons,latency)
    return historical


def build_report(summary, scenarios, comparisons, latency):
    import numpy as np
    rows='| Threshold | Success with TR | Success without TR | Reuse with TR | Reuse without TR | Reuse gain | Latency Δ (ms) | recovered / lost |\n|---:|---:|---:|---:|---:|---:|---:|---:|\n'
    for r in summary:
        rows+=f"| {r['threshold']:.3f} | {r['successes_with_task_relevance']}/9 | {r['successes_without_task_relevance']}/9 | {r['reuse_with_task_relevance']*100:.1f}% | {r['reuse_without_task_relevance']*100:.1f}% | {r['reuse_gain']*100:+.1f} pp | {r['mean_latency_difference_ms']:+.1f} | {r['recovered_scenarios']} / {r['lost_scenarios']} |\n"
    scenario='| τ | Task/state | With TR | Pure semantic | Outcome | Reuse TR | Reuse pure | Δ reuse (pp) | Δ steps | Δ latency (ms) |\n|---:|---|---:|---:|---|---:|---:|---:|---:|---:|\n'
    for x in comparisons:
        scenario+=f"| {x['threshold']:.3f} | {x['task_id']}/{x['state_id']} | {'success' if x['success_with_task_relevance'] else 'failure'} | {'success' if x['success_without_task_relevance'] else 'failure'} | {x['outcome_change']} | {x['reuse_with_task_relevance']*100:.1f}% | {x['reuse_without_task_relevance']*100:.1f}% | {x['reuse_gain']*100:+.1f} | {x['steps_without_task_relevance']-x['steps_with_task_relevance']:+d} | {x['latency_difference_ms']:+.1f} |\n"
    best=max(summary,key=lambda r:(r['successes_without_task_relevance'],r['reuse_without_task_relevance'],-r['mean_latency_without_task_relevance_ms']))
    sem='| Threshold | Mean semantic FG patches | Mean FG coverage | Mean BG coverage | Mean BG-streak refresh patches | K rows skipped | V rows skipped |\n|---:|---:|---:|---:|---:|---:|---:|\n'
    for r in summary:
        sem+=f"| {r['threshold']:.3f} | {r['mean_semantic_fg_patches_without_task_relevance']:.1f}/256 | {r['mean_semantic_fg_coverage_without_task_relevance']*100:.1f}% | {r['mean_semantic_bg_coverage_without_task_relevance']*100:.1f}% | {r['mean_streak_refreshes_without_task_relevance']:.1f} | {r['actual_K_rows_skipped_without_task_relevance']:,} | {r['actual_V_rows_skipped_without_task_relevance']:,} |\n"
    report=f'''# E3 Global BG-streak-5 — Pure Semantic Threshold Sweep

**Status: COMPLETE** — four thresholds × nine LIBERO Spatial scenarios (36 episodes). Task relevance and gripper protection were disabled; no model was trained and the policy/cache methodology was not otherwise changed.

## Executive result

| Threshold | Success with TR | Success without TR | Reuse with TR | Reuse without TR | Reuse gain | Latency Δ (ms) | recovered / lost |
|---:|---:|---:|---:|---:|---:|---:|---:|
{''.join(line for line in rows.splitlines(keepends=True)[2:])}
The table is paired by task/state, but the runs have separate closed-loop trajectories. Historical task-relevance runs are not contemporaneous controls. Latency differences are descriptive, not a controlled speedup claim. Projection row omissions alone do not establish acceleration.

## Protocol and validation

- Checkpoints: pinned E3 Expanded epoch-26 block-24/projection checkpoint, frozen CLIP text tower, and original OpenVLA LIBERO Spatial policy.
- Four external probability thresholds: 0.430, 0.450, 0.475, 0.500. The scoring function and semantic query manifest are unchanged.
- Foreground: maximum existing query score `sigmoid(cosine) >= threshold`. Pure-semantic refresh: `FG OR BG-streak-due`; every background patch refreshes after five consecutive BG observations. No attention map is extracted or ranked. No gripper-specific protection exists.
- R5-derived rolling per-token cache, full Q computation, actual K/V projection skipping, same mask across 32 layers, initial full refresh, task/state matrix, seed 7, 10 settling actions, horizon 220.
- CUDA smoke: six decisions at 0.430 passed. Attention-protected count was zero on all six decisions; K/V projection-row omissions matched; initial action-token IDs exactly matched the saved task4/state0 task-relevance run. Finalization additionally checks initial action-token parity for all 36 threshold/scenario cells; see `initial_action_parity.csv`.
- Existing bounded dense-reference validation was checked and linked in preflight. Runtime selection and cache assembly use the existing implementation with attention diagnostics disabled.

## Per-threshold summary

{rows}

### Semantic classification and projection work

{sem}
## Paired scenario results

{scenario}

## Figures

![Success versus threshold](figures/success_vs_threshold.png)

![Effective reuse versus threshold](figures/reuse_vs_threshold.png)

![Success versus effective reuse](figures/success_vs_reuse.png)

![Latency versus effective reuse](figures/latency_vs_reuse.png)

![Per-scenario success](figures/scenario_success_comparison.png)
## Findings and caveats

The best observed pure-semantic configuration under the predeclared ordering (success, then actual reuse, then latency) was **{best['threshold']:.3f}**: {best['successes_without_task_relevance']}/9 successes and {best['reuse_without_task_relevance']*100:.1f}% effective reuse. This is only the best among nine regression scenarios, not evidence of generalization.

The core question is whether task-relevance protection is useful. Use the paired table to inspect recovered/lost task-state outcomes and measured reuse differences; do not infer that removing attention caused an individual success/failure without controlled action-level interventions. Lower thresholds can change both semantic foreground and later BG-streak schedules, so observed reuse gains are measured from actual decisions rather than computed as the prior attention percentage.

Latency: pure-semantic overall mean {latency['pure_semantic']['mean_ms']:.2f} ms, median {latency['pure_semantic']['median_ms']:.2f} ms, P95 {latency['pure_semantic']['p95_ms']:.2f} ms; initial full-refresh mean {latency['pure_semantic']['initial_full_refresh_mean_ms']:.2f} ms; selective-decision mean {latency['pure_semantic']['selective_decision_mean_ms']:.2f} ms. The prior runs were measured separately under the same configured runtime, so latency deltas are indicative only. Attention sidecar/ranking overhead in this primary path is zero by design; normal OpenVLA self-attention remains enabled.

No oracle role metric is reported here: the recent audit found unresolved orientation/crop alignment for those optional labels. The primary closed-loop experiment does not depend on those labels. Per-decision RGB, simulator state, semantic scores/masks, streaks, fresh/reuse masks, source steps, generated tokens, policy/environment actions and SHA-256 values are stored under `diagnostic_records/` locally; large arrays are intentionally not included in the compact publication.

This is the established nine-cell regression benchmark, not an independent holdout. No specific reused patch is claimed to cause a failure.

## Reproduction

```bash
python experiments/kv_cache/experiments/e3_global_hybrid_r5/pure_semantic_sweep.py
```

To resume safely, rerun the same command. Completed threshold summaries with matching fingerprints are retained; incomplete scenarios resume from their validated scenario outputs.
'''
    (OUT/'EXPERIMENT_REPORT.md').write_text(report)
    readme=f'''# Pure-semantic BG-streak-5 threshold sweep

Four thresholds, 36 completed closed-loop episodes; task relevance disabled.

- [Full report](EXPERIMENT_REPORT.md)
- [Configuration](experiment_configuration.json)
- [Preflight validation](preflight_validation.json)
- [Threshold summary](threshold_summary.csv)
- [Machine-readable summary](summary.json)
- [Scenario metrics](per_scenario_metrics.csv)
- [Paired TR comparison](task_relevance_comparison.csv)
- [Per-decision metrics](per_decision_metrics.csv)
- [All 36 initial action parity checks](initial_action_parity.csv)
- [Projection skip rows](projection_skip_metrics.csv)
- [Latency](latency_metrics.json)
- [Run status](RUN_STATUS.json)
- [Visual gallery](visual_gallery/README.md)

Per-decision compressed diagnostic archives are stored locally and not pushed.
'''
    (OUT/'README.md').write_text(readme)
    generate_figures(summary, scenarios, comparisons)
    gallery=OUT/'visual_gallery'; gallery.mkdir(parents=True,exist_ok=True)
    generate_visual_gallery()
    (gallery/'README.md').write_text('# Pure-semantic reuse mask comparisons\n\nRepresentative exact policy-input RGB and effective FG/BG masks on OpenVLA’s native 16×16 token grid. These are model-selected masks, not oracle labels.\n\n'+''.join(f"### {p.stem.replace('_',' ')}\n\n![{p.stem}]({p.name})\n\n" for p in sorted(gallery.glob('*.png'))))
    parent_report=PARENT/'EXPERIMENT_REPORT.md'
    text=parent_report.read_text()
    marker='## Addendum — E3 Global BG-streak-5 pure-semantic threshold sweep'
    if marker in text: text=text[:text.index(marker)].rstrip()
    text+=f"\n\n{marker}\n\nThe isolated pure-semantic BG-streak-5 sweep is complete: four thresholds (0.430/0.450/0.475/0.500), with task relevance and gripper protection disabled, across the same nine LIBERO Spatial task/state scenarios. See [`bg_streak5/threshold_sweep_no_task_relevance/EXPERIMENT_REPORT.md`](bg_streak5/threshold_sweep_no_task_relevance/EXPERIMENT_REPORT.md) and its paired comparison CSV. The historical task-relevance runs are not contemporaneous controls; latency differences are descriptive. No model training, policy-weight changes or oracle-mask-dependent selection was used.\n"
    parent_report.write_text(text)


def generate_figures(summary, scenarios, comparisons):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figdir=OUT/'figures'; figdir.mkdir(parents=True,exist_ok=True)
    x=[r['threshold'] for r in summary]
    fig,ax=plt.subplots(figsize=(7,4.5));ax.plot(x,[r['successes_with_task_relevance'] for r in summary],marker='o',label='with task relevance');ax.plot(x,[r['successes_without_task_relevance'] for r in summary],marker='o',label='pure semantic');ax.set(xticks=x,ylim=(0,9),xlabel='FG probability threshold',ylabel='LIBERO successes / 9');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(figdir/'success_vs_threshold.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.5));ax.plot(x,[r['reuse_with_task_relevance']*100 for r in summary],marker='o',label='with task relevance');ax.plot(x,[r['reuse_without_task_relevance']*100 for r in summary],marker='o',label='pure semantic');ax.set(xticks=x,xlabel='FG probability threshold',ylabel='effective visual-token reuse (%)');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(figdir/'reuse_vs_threshold.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.5));ax.scatter([r['reuse_without_task_relevance']*100 for r in summary],[r['successes_without_task_relevance'] for r in summary],label='pure semantic');ax.scatter([r['reuse_with_task_relevance']*100 for r in summary],[r['successes_with_task_relevance'] for r in summary],label='with task relevance');
    for r in summary: ax.annotate(f"{r['threshold']:.3f}",(r['reuse_without_task_relevance']*100,r['successes_without_task_relevance']))
    ax.set(xlabel='effective visual-token reuse (%)',ylabel='LIBERO successes / 9');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(figdir/'success_vs_reuse.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.5));ax.scatter([r['reuse_without_task_relevance']*100 for r in summary],[r['mean_latency_without_task_relevance_ms'] for r in summary],label='pure semantic');ax.scatter([r['reuse_with_task_relevance']*100 for r in summary],[r['mean_latency_with_task_relevance_ms'] for r in summary],label='with task relevance');ax.set(xlabel='effective visual-token reuse (%)',ylabel='mean policy inference latency (ms)');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(figdir/'latency_vs_reuse.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(4,1,figsize=(10,10),sharex=True)
    for ax,tau in zip(axs,[r['threshold'] for r in summary]):
        q=[r for r in comparisons if r['threshold']==tau]; idx=range(9)
        ax.bar([i-.18 for i in idx],[1 if r['success_with_task_relevance'] else 0 for i,r in enumerate(q)],.36,label='with TR')
        ax.bar([i+.18 for i in idx],[1 if r['success_without_task_relevance'] else 0 for i,r in enumerate(q)],.36,label='pure semantic')
        ax.set_ylabel(f'τ={tau:.3f}');ax.set_ylim(0,1.25);ax.set_yticks([0,1],['fail','success']);ax.grid(axis='y',alpha=.2)
    axs[0].legend(ncol=2);axs[-1].set_xticks(range(9),[f"{r['task_id']}/{r['state_id']}" for r in comparisons[:9]],rotation=0);axs[-1].set_xlabel('task / initial state');fig.tight_layout();fig.savefig(figdir/'scenario_success_comparison.png',dpi=150);plt.close(fig)


def generate_visual_gallery():
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    gallery=OUT/'visual_gallery'; gallery.mkdir(parents=True,exist_ok=True)
    for tau in THRESHOLDS:
        folder=DIAGNOSTICS/f'tau_{tau:.3f}'.replace('.','p')/'task4_state1'
        path=folder/'decision_0010.npz'
        if not path.exists(): path=folder/'decision_0001.npz'
        if not path.exists(): raise FileNotFoundError(f'No RGB/mask diagnostic example for threshold {tau}')
        with np.load(path,allow_pickle=False) as z:
            rgb=z['policy_input_rgb']; fg=z['semantic_fg'].reshape(16,16)
            due=z['streak_refresh'].reshape(16,16); fresh=z['fresh_mask'].reshape(16,16)
            reuse=z['reuse_mask'].reshape(16,16)
        fig,axs=plt.subplots(1,5,figsize=(16,3.8))
        axs[0].imshow(rgb); axs[0].set_title('Policy RGB')
        for ax,mask,title,cmap in ((axs[1],fg,'Semantic FG','Greens'),(axs[2],due,'BG streak refresh','Oranges'),
                                   (axs[3],fresh,'Recompute mask','Reds'),(axs[4],reuse,'Effective reuse','Blues')):
            ax.imshow(mask,cmap=cmap,vmin=0,vmax=1,interpolation='nearest')
            ax.set_title(f'{title}\n{int(mask.sum())}/256 patches')
            ax.set_xticks(np.arange(-.5,16,1),minor=True); ax.set_yticks(np.arange(-.5,16,1),minor=True)
            ax.grid(which='minor',color='white',lw=.35,alpha=.6)
        for ax in axs: ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f'Pure semantic τ={tau:.3f} | task 4 / state 1 / decision {path.stem[-4:]}')
        fig.tight_layout()
        tag=f'{tau:.3f}'.replace('.','p')
        fig.savefig(gallery/f'tau_{tag}_task4_state1_mask.png',dpi=160)
        plt.close(fig)


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'logs').mkdir(exist_ok=True)
    lock=(OUT/'worker.lock').open('w')
    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: raise SystemExit('Pure-semantic sweep already has a worker lock')
    status_path=OUT/'RUN_STATUS.json'
    status={'status':'running','stage':'preflight','thresholds':list(THRESHOLDS),'completed_thresholds':[],
        'completed_scenarios':[],'total_thresholds':4,'total_episodes':36,'updated_unix':time.time(),
        'resume_command':f'python {HERE}/pure_semantic_sweep.py'}
    atomic_json(status_path,status)
    smoke=OUT/'smoke_tau_0p430'
    if not (smoke/'smoke_validation.json').exists():
        cmd=[sys.executable,str(HERE/'e3_bg_streak5.py'),'--threshold','0.430','--disable-task-relevance','--smoke','--output-dir',str(smoke)]
        with (OUT/'logs'/'smoke.log').open('a') as log:
            if subprocess.run(cmd,cwd=REPO,stdout=log,stderr=subprocess.STDOUT).returncode: raise RuntimeError('CUDA smoke failed')
    write_preflight(smoke)
    for tau in THRESHOLDS:
        tag=f'tau_{tau:.3f}'.replace('.','p'); child=OUT/tag; summary=child/'summary.json'
        if summary.exists() and json.loads(summary.read_text()).get('status')=='complete':
            status['completed_thresholds'].append(tau); atomic_json(status_path,status); continue
        status.update({'stage':'closed_loop_evaluation','active_threshold':tau,'updated_unix':time.time()});atomic_json(status_path,status)
        cmd=[sys.executable,str(HERE/'e3_bg_streak5.py'),'--threshold',f'{tau:.3f}','--disable-task-relevance','--resume',
             '--output-dir',str(child),'--diagnostic-dir',str(DIAGNOSTICS/tag)]
        child.mkdir(parents=True,exist_ok=True)
        with (OUT/'logs'/f'{tag}.log').open('a') as log:
            log.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] START {' '.join(cmd)}\n"); log.flush()
            proc=subprocess.run(cmd,cwd=REPO,stdout=log,stderr=subprocess.STDOUT,check=False)
            log.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] EXIT={proc.returncode}\n");log.flush()
        if proc.returncode:
            status.update({'status':'failed','stage':'closed_loop_evaluation','failed_threshold':tau,'exit_code':proc.returncode,'updated_unix':time.time()});atomic_json(status_path,status)
            raise SystemExit(proc.returncode)
        status['completed_thresholds'].append(tau)
        child_eps=[json.loads((OUT/f'tau_{tau:.3f}'.replace('.','p')/'episodes'/f'task{t}_state{s}.json').read_text()) for t,s in SCENARIOS]
        status['completed_scenarios'].extend([{'threshold':tau,'task_id':e['task_id'],'state_id':e['state_id'],'success':e['success'],'steps':e['steps']} for e in child_eps])
        status['updated_unix']=time.time();atomic_json(status_path,status)
    status.update({'stage':'reporting','updated_unix':time.time()});atomic_json(status_path,status)
    summary=finalize()
    status.update({'status':'complete','stage':'complete','updated_unix':time.time(),'report':str(OUT/'EXPERIMENT_REPORT.md'),
        'completed_thresholds':list(THRESHOLDS),'completed_episodes':36,'latest_commit_pending':True})
    atomic_json(status_path,status)
    print(json.dumps(status,indent=2),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
    if args.preflight_only:
        print(json.dumps({'cpu_checks':preflight_cpu(),'thresholds':THRESHOLDS},indent=2))
    else: run()
