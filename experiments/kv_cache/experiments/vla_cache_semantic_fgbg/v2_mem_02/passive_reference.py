"""Passive MEM-02 capture helpers for the frozen V2 runner.

This module only snapshots values already produced by OpenVLA/VLA-Cache. It
does not alter token selection, cache contents, attention outputs, or actions.
"""
from __future__ import annotations

import hashlib
import numpy as np
import torch

SAMPLED_FIXED_DECISIONS = (10, 40, 80)
MAX_SAMPLES_PER_EPISODE = 4
FEATURE_DRIFT_TAU = 0.05570436269044876


def _kv_layers(state):
    if state is None:
        return []
    cache = state.get("past_key_values") if isinstance(state, dict) else state
    if cache is None:
        return []
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        return list(zip(cache.key_cache, cache.value_cache))
    return list(cache)


def cache_fingerprint(state) -> str:
    """Hash a cache for before/after mutation checks without serializing it."""
    h = hashlib.sha256()
    for pair in _kv_layers(state):
        for tensor in pair:
            h.update(tensor.detach().contiguous().view(torch.uint8).cpu().numpy())
    return h.hexdigest()


def snapshot_patch_kv(state, patch_ids):
    """Copy only selected visual positions (DINO row-major IDs 0..255)."""
    ids = np.asarray(patch_ids, dtype=np.int64)
    layers = _kv_layers(state)
    if not layers:
        raise RuntimeError("Cannot snapshot absent incoming KV cache")
    seq_ids = torch.as_tensor(ids + 1, dtype=torch.long, device=layers[0][0].device)
    keys, values = [], []
    for li, (key, value) in enumerate(layers):
        if key.ndim != 4 or value.ndim != 4 or key.shape[-2] <= 256 or value.shape[-2] <= 256:
            raise RuntimeError(f"Layer {li} cache shape is incompatible with BOS + 256 visual tokens")
        # CPU NumPy lacks native BF16 support; FP32 preserves the captured
        # values sufficiently for analysis and avoids dtype-dependent failures.
        keys.append(key[0].index_select(-2, seq_ids).detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().copy())
        values.append(value[0].index_select(-2, seq_ids).detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().copy())
    return {"patch_ids": ids, "key": np.stack(keys), "value": np.stack(values)}


def compare_patch_kv(reference_state, actual_state, patch_ids=None):
    """Per-layer/per-patch K/V relative-L2 and cosine distance on positions 1..256."""
    refs, acts = _kv_layers(reference_state), _kv_layers(actual_state)
    if len(refs) != 32 or len(acts) != 32:
        raise RuntimeError(f"Expected 32 KV layers, reference={len(refs)}, actual={len(acts)}")
    ids = np.arange(256, dtype=np.int64) if patch_ids is None else np.asarray(patch_ids, np.int64)
    seq_ids = torch.as_tensor(ids + 1, dtype=torch.long)
    out = {}
    for name, index in (("key", 0), ("value", 1)):
        rel_l2, cos = [], []
        for li in range(32):
            ref = refs[li][index][0].index_select(-2, seq_ids.to(refs[li][index].device)).detach().float().cpu().numpy()
            act = acts[li][index][0].index_select(-2, seq_ids.to(acts[li][index].device)).detach().float().cpu().numpy()
            # [heads, patches, dim] -> [patches, flattened heads/dim]
            ref = ref.transpose(1, 0, 2)
            act = act.transpose(1, 0, 2)
            ref = ref.reshape(len(ids), ref.shape[1] * ref.shape[2])
            act = act.reshape(len(ids), act.shape[1] * act.shape[2])
            delta = act - ref
            rel_l2.append(np.linalg.norm(delta, axis=-1) / np.maximum(np.linalg.norm(ref, axis=-1), 1e-12))
            den = np.linalg.norm(act, axis=-1) * np.linalg.norm(ref, axis=-1)
            sim = np.divide(np.sum(act * ref, axis=-1), den, out=np.full(len(ids), np.nan), where=den > 1e-12)
            cos.append(1.0 - sim)
        out[f"{name}_relative_l2"] = np.stack(rel_l2).astype(np.float32)
        out[f"{name}_cosine_distance"] = np.stack(cos).astype(np.float32)
    out["patch_ids"] = ids
    return out


def compare_snapshot_to_reference(snapshot, reference_state):
    """Compare incoming selective cache values captured before cache mutation."""
    refs = _kv_layers(reference_state)
    ids = np.asarray(snapshot["patch_ids"], np.int64)
    if len(refs) != snapshot["key"].shape[0]:
        raise RuntimeError("Incoming snapshot and reference layer counts differ")
    result = {"patch_ids": ids}
    for name in ("key", "value"):
        ref_rows, act_rows = [], []
        for li, pair in enumerate(refs):
            ref = pair[0 if name == "key" else 1][0].index_select(
                -2, torch.as_tensor(ids + 1, device=pair[0 if name == "key" else 1].device)
            ).detach().float().cpu().numpy().transpose(1, 0, 2)
            ref = ref.reshape(len(ids), ref.shape[1] * ref.shape[2])
            act = snapshot[name][li].astype(np.float32).transpose(1, 0, 2)
            act = act.reshape(len(ids), act.shape[1] * act.shape[2])
            ref_rows.append(ref); act_rows.append(act)
        ref = np.stack(ref_rows); act = np.stack(act_rows)
        delta = act - ref
        den = np.linalg.norm(act, axis=-1) * np.linalg.norm(ref, axis=-1)
        sim = np.divide(np.sum(act * ref, axis=-1), den, out=np.full(den.shape, np.nan), where=den > 1e-12)
        result[f"incoming_{name}_relative_l2"] = (np.linalg.norm(delta, axis=-1) / np.maximum(np.linalg.norm(ref, axis=-1), 1e-12)).astype(np.float32)
        result[f"incoming_{name}_cosine_distance"] = (1.0 - sim).astype(np.float32)
    return result


def maybe_capture_decision(decision, trace, features, observer, incoming_state):
    """Select fixed samples and the first eligible aged/high-drift reuse event."""
    if incoming_state is None or trace is None:
        return None
    reused = np.asarray(trace.reusable_lm_positions or (), dtype=np.int64) - 1
    reused = reused[(reused >= 0) & (reused < 256)]
    fixed = int(decision) in SAMPLED_FIXED_DECISIONS
    ages = np.zeros((32, len(reused)), np.int32)
    valid = np.zeros((32, len(reused)), bool)
    drift = np.zeros((32, len(reused)), np.float32)
    event = False
    if reused.size:
        ages = int(decision) - observer.source_step[:, reused]
        valid = observer.source_step[:, reused] >= 0
        candidate_layer, candidate_col = np.where(valid & (ages >= 10))
        if len(candidate_layer):
            candidate_patch = reused[candidate_col]
            cur = np.asarray(features, np.float32)[candidate_patch]
            src = observer.source_feature[candidate_layer, candidate_patch].astype(np.float32)
            denom = np.linalg.norm(cur, axis=-1) * np.linalg.norm(src, axis=-1)
            sim = np.divide(np.sum(cur * src, axis=-1), denom,
                            out=np.full(denom.shape, np.nan, np.float32), where=denom > 1e-12)
            selected_drift = 1.0 - sim
            drift[candidate_layer, candidate_col] = selected_drift
            event = bool(np.any(selected_drift > FEATURE_DRIFT_TAU))
    if not (fixed or event):
        return None
    return {"fixed_sample": fixed, "aged_drift_event": event,
            "decision": int(decision), "patch_ids": reused,
            "source_age_by_layer": np.maximum(ages, 0).astype(np.int16),
            "source_known_by_layer": valid,
            "feature_drift_by_layer": drift.astype(np.float32)}
