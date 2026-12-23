#!/usr/bin/env python3
"""Exact, resumable episode-level source-drift summaries for frozen C policies.

The original implementation gathered a 1024-D feature pair for every retained
layer/token row even when many layers shared the same (source decision, token)
pair. This version computes each unique pair once and carries its exact layer
row multiplicity as a weight. Weighted order statistics reproduce NumPy's
linear percentile over the expanded row population without materializing it.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from analyze_recycling import simulate_rows  # imported for policy provenance

POLICIES = ('V2', 'KEEP_A', 'B0', 'B25', 'B50', 'B75', 'B100')
FIELDS = ('partition', 'suite', 'task', 'episode', 'policy', 'decisions',
          'retained_layer_patch_rows', 'source_drift_mean', 'source_drift_p50',
          'source_drift_p95', 'source_drift_max', 'source_age_mean',
          'source_age_p95', 'counterfactual_row_vectors_checked')


def counterfactual_key(suite, episode, step, policy):
    return (suite, episode, int(step), policy)


def policy_masks(eligible, static, streak, base, schedule, full):
    if full:
        return {p: np.ones((32, 256), dtype=bool) for p in POLICIES}
    ids = np.flatnonzero(eligible)
    order = np.asarray(sorted(ids, key=lambda k: (not static[k], -int(streak[k]), k)), dtype=np.int32)
    masks = {'V2': base.copy()}
    budget = (~base).sum(axis=1).astype(np.int32)
    keep = np.ones((32, 256), dtype=bool)
    for layer in range(32):
        keep[layer, order[:int(budget[layer])]] = False
    masks['KEEP_A'] = keep
    remaining = np.asarray([x for x in order if static[x] and keep[2, x]], dtype=np.int32)
    for pct, name in ((0., 'B0'), (.25, 'B25'), (.5, 'B50'), (.75, 'B75'), (1., 'B100')):
        n = int(np.floor(pct * len(remaining)))
        chosen = set(map(int, order[:int(budget[2])]))
        chosen.update(map(int, remaining[:n]))
        bmask = np.ones((32, 256), dtype=bool)
        for layer in range(2, 32):
            target = max(len(chosen), int(budget[layer]))
            for idx in order:
                if len(chosen) >= target:
                    break
                chosen.add(int(idx))
            bmask[layer, list(chosen)] = False
        masks[name] = bmask
    return masks


def _at_weighted_order(values, weights, index):
    """Value at zero-based order index of a repeated-value population."""
    return values[np.searchsorted(np.cumsum(weights, dtype=np.int64), index + 1, side='left')]


def weighted_percentile(values, weights, q):
    """Equivalent to np.percentile(np.repeat(values, weights), q), linear method."""
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.int64)
    valid = weights > 0
    values, weights = values[valid], weights[valid]
    if not len(values):
        return float('nan')
    order = np.argsort(values, kind='stable')
    values, weights = values[order], weights[order]
    n = int(weights.sum())
    h = (n - 1) * float(q) / 100.0
    lo, hi = int(np.floor(h)), int(np.ceil(h))
    a = float(_at_weighted_order(values, weights, lo))
    b = float(_at_weighted_order(values, weights, hi))
    return a + (b - a) * (h - lo)


def unique_source_token_pairs(source, retained):
    """Deduplicate source/token lookups while preserving exact layer-row weights."""
    valid = retained & (source >= 0)
    coords = np.argwhere(valid)
    if not len(coords):
        return np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.int64)
    pairs = np.stack((source[valid].astype(np.int32), coords[:, 1].astype(np.int32)), axis=1)
    unique, counts = np.unique(pairs, axis=0, return_counts=True)
    return unique, counts.astype(np.int64)


def _atomic_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--derived', type=Path, required=True)
    ap.add_argument('--ledger-root', type=Path, required=True)
    ap.add_argument('--partition', type=Path, required=True)
    ap.add_argument('--counterfactual-csv', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--episode-limit', type=int, default=0)
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    started = time.monotonic()
    expected = {}
    with a.counterfactual_csv.open() as f:
        for r in csv.DictReader(f):
            expected[counterfactual_key(r['suite'], r['episode'], r['step'], r['policy'])] = np.fromstring(
                r['layer_omissions'], sep=';', dtype=np.int32)
    part = {(x['suite'], int(x['task_id'])): x['partition']
            for x in json.loads(a.partition.read_text())['tasks']}
    progress_path = a.out.with_suffix(a.out.suffix + '.progress.csv')
    rows = []
    completed = set()
    if a.resume and progress_path.exists():
        with progress_path.open() as f:
            rows = list(csv.DictReader(f))
        completed = {(r['suite'], r['episode']) for r in rows}
    paths = sorted(a.derived.glob('*/*.npz'))
    if a.episode_limit:
        paths = paths[:a.episode_limit]
    fail = []
    total_checks = 0
    ep_index = 0
    for path in paths:
        suite, episode = path.parent.name, path.stem
        if (suite, episode) in completed:
            continue
        task = int(episode.split('_')[0])
        ledger = a.ledger_root / suite / 'V2-E3-Gripper' / 'episodes' / f'{episode}.json'
        ds = {int(d['policy_decision']): d for d in json.loads(ledger.read_text())['decisions']}
        with np.load(path, allow_pickle=False) as z:
            v = {k: z[k] for k in ('steps', 'features', 'foreground', 'gripper', 'selector_reusable',
                                  'processed_by_layer', 'age_before', 'kv_source_step',
                                  'task_relevance_valid', 'task_relevance_top120', 'full_refresh_fallback')}
        sources = {p: np.full((32, 256), -1, dtype=np.int32) for p in POLICIES}
        streak = np.zeros(256, dtype=np.int32)
        # Store unique distances with row multiplicity, not expanded layer rows.
        drift_values = {p: [] for p in POLICIES}
        drift_weights = {p: [] for p in POLICIES}
        age_values = {p: [] for p in POLICIES}
        age_weights = {p: [] for p in POLICIES}
        checks = 0
        token_ids = np.broadcast_to(np.arange(256, dtype=np.int32), (32, 256))
        for t, step0 in enumerate(v['steps']):
            step = int(step0)
            d = ds[step]
            eligible = v['selector_reusable'][t]
            streak = np.where(eligible, streak + 1, 0)
            static = eligible & (streak >= 1)
            base = v['processed_by_layer'][t]
            full = bool(d['full_refresh_decision'] or v['full_refresh_fallback'][t])
            masks = policy_masks(eligible, static, streak, base, d.get('schedule') or [0.] * 32, full)
            current = v['features'][t].astype(np.float32)
            for policy, mask in masks.items():
                want = expected.get(counterfactual_key(suite, episode, step, policy))
                got = (~mask).sum(axis=1).astype(np.int32)
                if want is None or not np.array_equal(got, want):
                    fail.append({'suite': suite, 'episode': episode, 'step': step, 'policy': policy,
                                 'reason': 'counterfactual row vector mismatch'})
                    continue
                checks += 1
                src = sources[policy]
                retained = (~mask) & (src >= 0)
                if retained.any():
                    unique, counts = unique_source_token_pairs(src, retained)
                    old = v['features'][unique[:, 0], unique[:, 1]].astype(np.float32)
                    now = current[unique[:, 1]]
                    den = np.linalg.norm(old, axis=1) * np.linalg.norm(now, axis=1)
                    dist = 1.0 - np.sum(old * now, axis=1) / np.maximum(den, 1e-12)
                    drift_values[policy].append(dist.astype(np.float64))
                    drift_weights[policy].append(counts.astype(np.int64))
                    ages = (t - unique[:, 0]).astype(np.float64)
                    age_values[policy].append(ages)
                    age_weights[policy].append(counts.astype(np.int64))
                if policy == 'V2':
                    observed = v['age_before'][t]
                    ok = (src >= 0) & (observed >= 0)
                    if np.any((t - src)[ok] != observed[ok]):
                        fail.append({'suite': suite, 'episode': episode, 'step': step,
                                     'policy': 'V2', 'reason': 'source-age reconstruction mismatch'})
                src[mask] = t
            if len(fail) > 50:
                break
        if len(fail) > 50:
            break
        for policy in POLICIES:
            x = np.concatenate(drift_values[policy]) if drift_values[policy] else np.asarray([], dtype=np.float64)
            w = np.concatenate(drift_weights[policy]) if drift_weights[policy] else np.asarray([], dtype=np.int64)
            age = np.concatenate(age_values[policy]) if age_values[policy] else np.asarray([], dtype=np.float64)
            aw = np.concatenate(age_weights[policy]) if age_weights[policy] else np.asarray([], dtype=np.int64)
            count_rows = int(w.sum()) if len(w) else 0
            rows.append({'partition': part[(suite, task)], 'suite': suite, 'task': task, 'episode': episode,
                         'policy': policy, 'decisions': len(v['steps']), 'retained_layer_patch_rows': count_rows,
                         'source_drift_mean': float(np.average(x, weights=w)) if len(x) else '',
                         'source_drift_p50': weighted_percentile(x, w, 50) if len(x) else '',
                         'source_drift_p95': weighted_percentile(x, w, 95) if len(x) else '',
                         'source_drift_max': float(x.max()) if len(x) else '',
                         'source_age_mean': float(np.average(age, weights=aw)) if len(age) else '',
                         'source_age_p95': weighted_percentile(age, aw, 95) if len(age) else '',
                         'counterfactual_row_vectors_checked': checks})
        total_checks += checks
        _atomic_csv(progress_path, rows)
        ep_index += 1
        print(f'quantile episodes {len({(r["suite"],r["episode"]) for r in rows})}/200; vectors checked {total_checks}; elapsed {time.monotonic()-started:.1f}s', flush=True)
    if fail:
        report = {'episodes_processed': len({(r['suite'], r['episode']) for r in rows}),
                  'errors': fail[:50], 'error_count': len(fail), 'valid': False}
        a.out.with_suffix('.validation.json').write_text(json.dumps(report, indent=2) + '\n')
        raise SystemExit(1)
    # Resume accounting includes previously completed episodes and current rows.
    total_episodes = len({(r['suite'], r['episode']) for r in rows})
    total_checks = sum(int(r['counterfactual_row_vectors_checked']) for r in rows) // 7
    selected_ids = {(p.parent.name, p.stem) for p in paths}
    selected_decisions = len({(suite, ep, step) for suite, ep, step, pol in expected if (suite, ep) in selected_ids})
    expected_vectors = selected_decisions * 7
    final_rows = [dict(r) for r in rows]
    _atomic_csv(a.out, final_rows)
    validation_file = a.counterfactual_csv.parent / 'mem03c_validation.json'
    if not validation_file.exists():
        validation_file = a.counterfactual_csv.parent / 'mem03c_validation.progress.json'
    source_validation = json.loads(validation_file.read_text())
    expected_episodes = len(paths) if a.episode_limit else 200
    report = {'episodes_processed': total_episodes, 'expected_episodes': expected_episodes,
              'episode_policy_rows': len(rows), 'expected_episode_policy_rows': expected_episodes * 7,
              'counterfactual_row_vectors_checked': total_checks, 'expected_row_vectors': expected_vectors,
              'errors': [], 'error_count': 0, 'valid': total_episodes == expected_episodes
              and len(rows) == expected_episodes * 7 and total_checks == expected_vectors,
              'quantile_definition': 'Each episode/policy percentile is over retained layer-patch rows with known simulated source; identical source-step/token feature distances are calculated once and weighted by exact layer-row multiplicity; NumPy linear percentile semantics are preserved.',
              'source_mem03c_validation': source_validation,
              'deduplicated_pair_calculation': True}
    a.out.with_suffix('.validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    if not report['valid']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
