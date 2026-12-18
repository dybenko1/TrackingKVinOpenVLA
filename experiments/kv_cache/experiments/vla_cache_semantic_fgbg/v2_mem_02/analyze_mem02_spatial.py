#!/usr/bin/env python3
"""CPU-only counterfactual spatial grouping and refresh-interval analysis.

Input is PassiveObserver NPZ records: one file per episode decision, with
``features`` [256,1024], ``categories`` [256], and
``processed_by_layer`` [32,256]. For MEM02I, a complete per-decision
``task_relevance_top120`` boolean mask [256] is required to measure missed
newly relevant patches. MEM01's ``task_relevant_background`` is a post-filter
selection outcome and is deliberately not substituted for that ranking mask.

All grouping/interval results are offline counterfactuals. They do not establish
that changing KV refresh behavior is safe or faster.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

GROUP_SIZES = (1, 2, 4)
INTERVALS = (1, 2, 3, 5, 10)
RELEVANCE_KEY = "task_relevance_top120"


def cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    denom = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    sim = np.divide(np.sum(a * b, axis=-1), denom,
                    out=np.full(denom.shape, np.nan, np.float32), where=denom > 1e-12)
    return np.clip(1.0 - sim, 0.0, 2.0)


def tile_ids(grid: int = 16, group: int = 1) -> np.ndarray:
    if grid % group:
        raise ValueError("group size must divide grid size")
    ids = np.empty((grid, grid), np.int32)
    idx = 0
    for r in range(0, grid, group):
        for c in range(0, grid, group):
            ids[r:r + group, c:c + group] = idx
            idx += 1
    return ids.reshape(-1)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_episodes(memory_root: Path, episode_root: Path, relevance_key: str = RELEVANCE_KEY):
    episodes = []
    relevance_present = True
    missing_relevance = []
    for ledger_path in sorted(episode_root.rglob("*.json")):
        ledger = json.loads(ledger_path.read_text())
        # The episode tree also contains auxiliary JSON metadata. Only complete
        # policy ledgers carry task/state identity and a decisions list.
        if (not isinstance(ledger, dict) or "task_id" not in ledger
                or "initial_state_id" not in ledger):
            continue
        task, state = int(ledger["task_id"]), int(ledger["initial_state_id"])
        decision_rows = {int(x["policy_decision"]): x for x in ledger.get("decisions", [])
                         if "policy_decision" in x}
        name = f"{task}_{state}"
        suite = str(ledger.get("suite", "unknown")).lower().replace("libero_", "")
        if suite == "10": suite = "long"
        folders = [p for p in memory_root.rglob(name) if p.is_dir() and any(p.glob("*.npz"))]
        matches = [p for p in folders if suite and suite in [part.lower().replace("libero_", "") for part in p.parts]]
        folder = (matches or folders)[0] if (matches or folders) else None
        if folder is None:
            continue
        paths = sorted(folder.glob("*.npz"), key=lambda p: int(p.stem))
        frames = []
        for path in paths:
            with np.load(path, allow_pickle=False) as z:
                required = ("features", "categories", "processed_by_layer")
                missing = [key for key in required if key not in z]
                if missing:
                    raise ValueError(f"{path}: missing required arrays {missing}")
                # Preserve the on-disk FP16 representation while loading a
                # suite. cosine_distance promotes each compared pair to FP32,
                # so this avoids a second full-size cache copy without changing
                # the values that enter the distance calculation.
                feat = np.asarray(z["features"], np.float16)
                cat = np.asarray(z["categories"], np.uint8)
                proc = np.asarray(z["processed_by_layer"], bool)
                if feat.shape != (256, 1024) or cat.shape != (256,) or proc.shape != (32, 256):
                    raise ValueError(f"{path}: unexpected shapes {feat.shape}, {cat.shape}, {proc.shape}")
                rel = None
                if relevance_key in z:
                    rel = np.asarray(z[relevance_key], bool)
                    if rel.shape != (256,):
                        raise ValueError(f"{path}: {relevance_key} must have shape [256]")
                    if "task_relevance_valid" in z and not bool(np.asarray(z["task_relevance_valid"]).item()):
                        rel = None
                        relevance_present = False
                        missing_relevance.append(str(path))
                else:
                    relevance_present = False
                    missing_relevance.append(str(path))
                frames.append({"decision": int(path.stem), "features": feat,
                               "categories": cat, "processed": proc,
                               "relevance": rel, "schedule": decision_rows.get(int(path.stem), {}).get("schedule"),
                               "reusable_positions": decision_rows.get(int(path.stem), {}).get("reusable_positions", []),
                               "path": str(path)})
        if frames:
            episodes.append({"episode": f"{suite}/{name}", "suite": suite, "task": task, "state": state,
                             "frames": sorted(frames, key=lambda x: x["decision"])})
    return episodes, relevance_present, missing_relevance


def _consecutive_pairs(frames):
    for prev, cur in zip(frames, frames[1:]):
        if cur["decision"] == prev["decision"] + 1:
            yield prev, cur


def calibrate_cutoff(episodes, q: float = .95) -> float:
    vals = []
    for ep in episodes:
        if ep["state"] != 0:
            continue
        for prev, cur in _consecutive_pairs(ep["frames"]):
            # Calibrate only on prior-category-known patch transitions.
            d = cosine_distance(cur["features"], prev["features"])
            valid = np.isfinite(d) & (prev["categories"] != 255)
            vals.extend(d[valid].tolist())
    if not vals:
        raise ValueError("no valid state-0 calibration transitions; pass --cutoff explicitly")
    return float(np.quantile(np.asarray(vals, np.float32), q))


def analyze_grouping(episodes, cutoff: float):
    rows = []
    for ep in episodes:
        frames = ep["frames"]
        for prev, cur in _consecutive_pairs(frames):
            drift = cosine_distance(cur["features"], prev["features"])
            valid = np.isfinite(drift)
            changed = valid & (drift > cutoff)
            actual = np.any(cur["processed"], axis=0)
            for g in GROUP_SIZES:
                ids = tile_ids(16, g)
                for gid in np.unique(ids):
                    m = ids == gid
                    n_valid = int(np.sum(valid & m))
                    if not n_valid:
                        continue
                    group_changed = bool(np.any(changed & m))
                    stable = valid & ~changed & m
                    members = np.flatnonzero(valid & m)
                    pair_i, pair_j = np.triu_indices(len(members), 1)
                    pair_n = int(len(pair_i))
                    if pair_n:
                        pair_changed = changed[members[pair_i]] & changed[members[pair_j]]
                        observed_pair = float(pair_changed.mean())
                        expected_pair = float(np.mean(changed[members]) ** 2)
                    else:
                        observed_pair = expected_pair = None
                    rows.append({"episode": ep["episode"], "task": ep["task"], "state": ep["state"],
                                 "decision": cur["decision"], "group_size": g, "group_id": int(gid),
                                 "valid_patches": n_valid, "group_changed": group_changed,
                                 "group_refresh_triggered": group_changed,
                                 "changed_patch_count": int(np.sum(changed & m)),
                                 "stable_patch_count": int(np.sum(stable)),
                                 "within_group_valid_pair_count": pair_n,
                                 "within_group_observed_joint_change_probability": observed_pair,
                                 "within_group_independence_expected_joint_probability": expected_pair,
                                 "within_group_excess_joint_change_probability": (observed_pair - expected_pair) if pair_n else None,
                                 "stable_members_invalidated_counterfactual": int(np.sum(stable)) if group_changed else 0,
                                 "actual_any_layer_refreshed_members": int(np.sum(actual & m)),
                                 "actual_stable_members_refreshed": int(np.sum(stable & actual)),
                                 "actual_refreshed_group": bool(np.any(actual & m))})

    # Group lifetime is the run length of consecutive group states with no
    # detected member change. A nonconsecutive decision terminates a run.
    lifetime = []
    for ep in episodes:
        frames = ep["frames"]
        if len(frames) < 2:
            continue
        for g in GROUP_SIZES:
            ids = tile_ids(16, g)
            runs = np.zeros(int(ids.max()) + 1, np.int32)
            last_decision = None
            for prev, cur in _consecutive_pairs(frames):
                drift = cosine_distance(cur["features"], prev["features"])
                valid = np.isfinite(drift)
                changed = valid & (drift > cutoff)
                for gid in range(len(runs)):
                    m = ids == gid
                    # Unknown all-member transitions break, rather than extend, lifetime.
                    if not np.any(valid & m):
                        if runs[gid]:
                            lifetime.append({"episode": ep["episode"], "task": ep["task"], "state": ep["state"],
                                             "group_size": g, "group_id": gid, "stable_transition_run": int(runs[gid])})
                        runs[gid] = 0
                    elif np.any(changed & m):
                        if runs[gid]:
                            lifetime.append({"episode": ep["episode"], "task": ep["task"], "state": ep["state"],
                                             "group_size": g, "group_id": gid, "stable_transition_run": int(runs[gid])})
                        runs[gid] = 0
                    else:
                        runs[gid] += 1
                last_decision = cur["decision"]
            for gid, run in enumerate(runs):
                if run:
                    lifetime.append({"episode": ep["episode"], "task": ep["task"], "state": ep["state"],
                                     "group_size": g, "group_id": gid, "stable_transition_run": int(run)})
    return rows, lifetime


def analyze_intervals(episodes, relevance_available: bool):
    rows = []
    for ep in episodes:
        frames = ep["frames"]
        if not frames:
            continue
        for interval in INTERVALS:
            source = frames[0]
            source_decision = source["decision"]
            for index, cur in enumerate(frames):
                prev = frames[index - 1] if index > 0 and cur["decision"] == frames[index - 1]["decision"] + 1 else None
                if cur["decision"] != frames[index - 1]["decision"] + 1 and index > 0:
                    source = cur
                    source_decision = cur["decision"]
                elif index == 0 or (cur["decision"] - source_decision) >= interval:
                    source = cur
                    source_decision = cur["decision"]
                is_refresh = cur["decision"] == source_decision
                drift = cosine_distance(cur["features"], source["features"])
                valid = np.isfinite(drift)
                rel_current, rel_source = cur["relevance"], source["relevance"]
                if relevance_available and rel_current is not None and rel_source is not None:
                    new_rel = rel_current & ~rel_source
                    missed_new = 0 if is_refresh else int(np.sum(new_rel))
                    new_rel_total = int(np.sum(new_rel))
                    overlap = (float(np.sum(rel_current & rel_source) / np.sum(rel_current | rel_source))
                               if np.any(rel_current | rel_source) else 1.0)
                else:
                    new_rel_total = None
                    missed_new = None
                    overlap = None
                actual_refresh = np.any(cur["processed"], axis=0)
                current_reuse = ~cur["processed"]
                previous_reuse = None if prev is None else ~prev["processed"]
                reuse_jaccards = [] if prev is None else []
                if previous_reuse is not None:
                    for layer in range(32):
                        union = int(np.sum(previous_reuse[layer] | current_reuse[layer]))
                        reuse_jaccards.append(float(np.sum(previous_reuse[layer] & current_reuse[layer]) / union) if union else 1.0)
                prev_schedule = None if prev is None or prev.get("schedule") is None else np.asarray(prev["schedule"], np.float32).reshape(-1)
                cur_schedule = None if cur.get("schedule") is None else np.asarray(cur["schedule"], np.float32).reshape(-1)
                schedule_l1 = (float(np.mean(np.abs(cur_schedule - prev_schedule)))
                    if prev_schedule is not None and cur_schedule is not None and cur_schedule.shape == prev_schedule.shape else None)
                rows.append({"episode": ep["episode"], "task": ep["task"], "state": ep["state"],
                             "decision": cur["decision"], "interval": interval,
                             "counterfactual_full_refresh": bool(is_refresh),
                             "source_decision": source_decision,
                             "counterfactual_age": cur["decision"] - source_decision,
                             "valid_feature_patches": int(valid.sum()),
                             "mean_source_relative_cosine_drift": float(np.mean(drift[valid])) if valid.any() else None,
                             "current_fg_patch_count": int(np.sum(cur["categories"] == 1)),
                             "current_gripper_patch_count": int(np.sum(cur["categories"] == 0)),
                             "actual_any_layer_refreshed_count": int(actual_refresh.sum()),
                             "actual_reused_patch_layer_rows": int(current_reuse.sum()),
                             "actual_reused_rows_changed_from_previous": None if previous_reuse is None else int(np.sum(previous_reuse != current_reuse)),
                             "mean_per_layer_reuse_position_jaccard": float(np.mean(reuse_jaccards)) if reuse_jaccards else None,
                             "adaptive_schedule_mean_absolute_change": schedule_l1,
                             "previous_schedule_layer_count": None if prev_schedule is None else int(prev_schedule.size),
                             "refresh_mask_overlap_iou": float(np.sum(actual_refresh & is_refresh) /
                                 max(1, np.sum(actual_refresh | is_refresh))),
                             "relevance_mask_available": bool(relevance_available),
                             "source_current_relevance_jaccard": overlap,
                             "new_relevant_patch_count": new_rel_total,
                             "missed_new_relevant_patch_count": missed_new})
    return rows


def run(memory_root: Path, episode_root: Path, out: Path, cutoff: float | None = None):
    episodes, relevance_available, missing = load_episodes(memory_root, episode_root)
    if not episodes:
        raise ValueError("no episode feature records found")
    cutoff_source = "explicit" if cutoff is not None else "state-0 95th percentile"
    cutoff = calibrate_cutoff(episodes) if cutoff is None else float(cutoff)
    group_rows, lifetime_rows = analyze_grouping(episodes, cutoff)
    interval_rows = analyze_intervals(episodes, relevance_available)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "mem02h_group_counterfactual.csv", group_rows)
    _write_csv(out / "mem02h_group_stable_lifetimes.csv", lifetime_rows)
    _write_csv(out / "mem02i_refresh_intervals.csv", interval_rows)
    summary = {"experiment": "V2-MEM-02H/I spatial counterfactual scaffold",
               "threshold": {"source": cutoff_source,
                             "cosine_distance": cutoff},
               "episodes": len(episodes), "decision_count": sum(len(e["frames"]) for e in episodes),
               "group_sizes": list(GROUP_SIZES), "intervals": list(INTERVALS),
               "task_relevance_top120": {"field": RELEVANCE_KEY, "available": relevance_available,
                   "missing_npz_count": len(missing),
                   "missing_examples": missing[:10],
                   "interpretation": ("MEM02 passive records contain the pre-filter top-120 attention ranking; interval persistence is measured from these masks."
                       if relevance_available else "Raw top-120 relevance ranking unavailable; post-filter MEM01 task_relevant_background is not substituted.")},
               "limitations": ["Offline counterfactual only; does not establish KV safety or latency benefit.",
                               "Group trigger is any changed member above the frozen feature-drift cutoff.",
                               "Interval refresh is a periodic all-token counterfactual; actual selector/cache behavior remains unchanged."]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--memory-root", required=True)
    p.add_argument("--episode-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cutoff", type=float, default=None,
                   help="optional fixed cosine-distance threshold; otherwise calibrate 95th percentile on state 0")
    a = p.parse_args()
    print(json.dumps(run(Path(a.memory_root), Path(a.episode_root), Path(a.out), a.cutoff), indent=2))


if __name__ == "__main__":
    main()
