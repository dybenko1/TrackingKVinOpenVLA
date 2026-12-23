#!/usr/bin/env python3
"""Resumable exact-value parity audit between source and derived NPZ rows.

The derived archive is materialized once per episode before iterating source
decisions. This avoids repeatedly decompressing all derived arrays at every
decision. Progress is atomically checkpointed by suite-qualified episode ID.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np

KEYS = (
    'features', 'foreground', 'gripper', 'categories', 'background_candidates',
    'task_relevant_background', 'task_relevance_top120', 'task_relevance_valid',
    'selector_reusable', 'processed_by_layer', 'age_before', 'age_after',
    'kv_source_step', 'consecutive_cosine_distance',
    'source_relative_cosine_distance', 'layer_hidden_rows', 'full_refresh_fallback',
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(tmp, path)


def source_signature(files):
    return [{'name': p.name, 'bytes': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns} for p in files]


def bitwise_array_equal(a, b):
    return (a.dtype == b.dtype and a.shape == b.shape and
            np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes())


def validate_episode(eid, src, dp):
    suite, ep = eid.split('/', 1)
    src_dir = src / suite / 'V2-E3-Gripper' / 'memory' / ep
    derived = dp / suite / (ep + '.npz')
    files = sorted(src_dir.glob('*.npz'), key=lambda p: int(p.stem))
    errors = []
    source_fields = source_files = elements = 0
    if not derived.is_file() or not files:
        return {'episode': eid, 'source_npz_rows_checked': 0, 'array_elements_compared': 0,
                'errors': [{'episode': eid, 'reason': 'missing derived or source rows'}],
                'derived_bytes': derived.stat().st_size if derived.exists() else None,
                'derived_sha256': sha256(derived) if derived.exists() else None,
                'source_signature': source_signature(files)}
    with np.load(derived, allow_pickle=False) as archive:
        derived_values = {k: archive[k] for k in KEYS if k in archive.files}
        if 'steps' not in archive.files:
            errors.append({'episode': eid, 'reason': 'derived steps missing'})
            steps = None
        else:
            steps = archive['steps']
            if not np.array_equal(steps, np.arange(len(files))):
                errors.append({'episode': eid, 'reason': 'step index mismatch', 'derived_steps': len(steps), 'source_npz_rows': len(files)})
        for key in KEYS:
            if key not in archive.files:
                errors.append({'episode': eid, 'field': key, 'reason': 'derived field missing'})
    for j, path in enumerate(files):
        source_files += 1
        try:
            named_step = int(path.stem)
        except ValueError:
            errors.append({'episode': eid, 'source_file': path.name, 'reason': 'non-integer source step'})
            continue
        if named_step != j:
            errors.append({'episode': eid, 'source_file': path.name, 'expected_step': j, 'reason': 'source step filename gap or ordering mismatch'})
        with np.load(path, allow_pickle=False) as source:
            for key in KEYS:
                if key not in source.files or key not in derived_values:
                    if key not in source.files:
                        errors.append({'episode': eid, 'step': j, 'field': key, 'reason': 'source field missing'})
                    continue
                x = source[key]
                y = derived_values[key][j]
                elements += x.size
                source_fields += 1
                # Byte comparison preserves NaN payloads and signed zero and
                # avoids treating matching NaNs as mismatches (array_equal's
                # default NaN semantics are not appropriate for this audit).
                byte_equal = bitwise_array_equal(x, y)
                if not byte_equal:
                    errors.append({'episode': eid, 'step': j, 'field': key,
                                   'source_shape': list(x.shape), 'derived_shape': list(y.shape),
                                   'source_dtype': str(x.dtype), 'derived_dtype': str(y.dtype),
                                   'reason': 'exact parity mismatch'})
    return {'episode': eid, 'source_npz_rows_checked': source_files,
            'array_elements_compared': elements, 'field_arrays_compared': source_fields,
            'errors': errors, 'derived_bytes': derived.stat().st_size,
            'derived_sha256': sha256(derived), 'source_signature': source_signature(files)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--closed-loop', type=Path, required=True)
    ap.add_argument('--partition', type=Path, required=True)
    ap.add_argument('--derived', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    manifest = json.loads(a.partition.read_text())
    episode_ids = [eid for task in manifest['tasks'] for eid in task['episode_ids']]
    progress_path = a.out.with_suffix('.progress.json')
    prior = {}
    if a.resume and progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if progress.get('partition_sha256') != sha256(a.partition):
            raise SystemExit('resume refused: partition manifest checksum changed')
        prior = {r['episode']: r for r in progress.get('episode_results', [])}
    results = dict(prior)
    for i, eid in enumerate(episode_ids, 1):
        suite, ep = eid.split('/', 1)
        source_dir = a.closed_loop / suite / 'V2-E3-Gripper' / 'memory' / ep
        source_files = sorted(source_dir.glob('*.npz'), key=lambda p: int(p.stem))
        derived = a.derived / suite / (ep + '.npz')
        old = results.get(eid)
        if old and not old.get('errors') and derived.is_file() and old.get('source_signature') == source_signature(source_files) and old.get('derived_sha256') == sha256(derived):
            print(f'resumed verified checkpoint {i}/{len(episode_ids)}: {eid}', flush=True)
            continue
        results[eid] = validate_episode(eid, a.closed_loop, a.derived)
        progress = {'partition_sha256': sha256(a.partition), 'episodes_expected': len(episode_ids),
                    'episodes_completed': len(results), 'episode_results': list(results.values())}
        atomic_json(progress_path, progress)
        if i % 5 == 0 or i == len(episode_ids):
            errors = sum(len(x['errors']) for x in results.values())
            rows = sum(x['source_npz_rows_checked'] for x in results.values())
            print(f'validated {len(results)}/{len(episode_ids)} episodes; source rows {rows}; errors {errors}', flush=True)
    episode_results = [results[eid] for eid in episode_ids if eid in results]
    errors = [e for row in episode_results for e in row['errors']]
    checksums = [{'episode': row['episode'], 'derived_bytes': row['derived_bytes'], 'derived_sha256': row['derived_sha256']} for row in episode_results if row.get('derived_sha256')]
    total_rows = sum(x['source_npz_rows_checked'] for x in episode_results)
    elements = sum(x['array_elements_compared'] for x in episode_results)
    valid = len(episode_results) == len(episode_ids) and total_rows == 42376 and not errors
    result = {'episodes_validated': len(episode_results), 'expected_episodes': len(episode_ids),
              'source_npz_rows_checked': total_rows, 'expected_source_npz_rows': 42376,
              'fields': list(KEYS), 'array_elements_compared': elements,
              'field_arrays_compared': sum(x.get('field_arrays_compared', 0) for x in episode_results),
              'exact_value_dtype_shape_parity': not errors, 'errors': errors[:100],
              'error_count': len(errors), 'derived_episode_checksums': checksums,
              'valid': valid,
              'scope': 'Exact array equality at every saved source decision and every retained field. Does not verify the raw source against model execution.'}
    atomic_json(a.out, result)
    print(json.dumps({k: result[k] for k in ('episodes_validated', 'expected_episodes', 'source_npz_rows_checked', 'expected_source_npz_rows', 'array_elements_compared', 'error_count', 'valid')}, indent=2))
    if not valid:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
