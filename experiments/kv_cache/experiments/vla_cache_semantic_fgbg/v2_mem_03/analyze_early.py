#!/usr/bin/env python3
"""KEEP-A/B frozen-input simulation with per-policy, resumable episode output."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from analyze_recycling import simulate_rows

POLICIES = ("V2", "KEEP_A", "B0", "B25", "B50", "B75", "B100")
FIELDS = ("suite", "task", "episode", "partition", "step", "policy", "static_count",
          "eligible_count", "omitted", "baseline_omitted", "additional_omitted",
          "budget_expansions", "age_mean", "source_drift_mean", "layer_omissions")

def write_json_atomic(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)

def episode_identity(suite, episode):
    """Unique key: episode basenames can repeat across LIBERO suites."""
    return f"{suite}/{episode}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--derived", type=Path, required=True)
    ap.add_argument("--ledger-root", type=Path, required=True)
    ap.add_argument("--partition", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--streak", type=int, required=True)
    ap.add_argument("--episode-limit", type=int, default=0, help="bounded smoke; zero means full corpus")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    partition_doc = json.loads(a.partition.read_text())
    parts = {(x["suite"], int(x["task_id"])): x["partition"] for x in partition_doc["tasks"]}
    final = a.out / "mem03c_counterfactual_rows.csv"
    partial = a.out / "mem03c_counterfactual_rows.partial.csv"
    audit_path = a.out / "mem03c_validation.progress.json"
    done = set()
    if a.resume and partial.exists():
        with partial.open() as f:
            done = {episode_identity(r["suite"], r["episode"]) for r in csv.DictReader(f)}
    elif a.resume and final.exists():
        # A prior process may have finalized just before the caller restarted.
        # Move its durable output back to resumable form instead of losing rows.
        os.replace(final, partial)
        with partial.open() as f:
            done = {episode_identity(r["suite"], r["episode"]) for r in csv.DictReader(f)}
    elif partial.exists():
        partial.unlink()
    audit = {"episodes": len(done), "decisions": 0, "baseline_processed_mismatch": 0,
             "keep_a_count_mismatch": 0, "keep_b_zero_mismatch": 0, "nesting_failures": 0,
             "protected_omission": 0, "source_age_mismatch_rows": 0,
             "source_age_checked_rows": 0, "source_step_mismatch_rows": 0,
             "source_step_checked_rows": 0, "b100_admission_mismatch": 0,
             "nonmonotonic_b_rows": 0, "invalid_steps": 0,
             "output_rows_per_policy_check": "expected seven rows per decision; checked after completion",
             "tau": 0.05570436269044876, "static_streak": a.streak}
    # A resumed partial is compact but prior audit counters are restored separately.
    prior = a.out / "mem03c_validation.progress.json"
    if a.resume and prior.exists():
        try:
            old = json.loads(prior.read_text())
            for k in audit:
                if k in old and isinstance(audit[k], int): audit[k] = old[k]
        except (OSError, ValueError):
            pass
    paths = sorted(a.derived.glob("*/*.npz"))
    if a.episode_limit: paths = paths[:a.episode_limit]
    mode = "a" if partial.exists() else "w"
    with partial.open(mode, newline="", buffering=1) as outf:
        writer = csv.DictWriter(outf, fieldnames=FIELDS)
        if mode == "w": writer.writeheader()
        for path in paths:
            suite = path.parent.name
            if path.stem.endswith(".tmp") or episode_identity(suite, path.stem) in done: continue
            task = int(path.stem.split("_")[0])
            ledger = a.ledger_root / suite / "V2-E3-Gripper" / "episodes" / (path.stem + ".json")
            with ledger.open() as f: decisions = {int(d["policy_decision"]): d for d in json.load(f)["decisions"]}
            with np.load(path, allow_pickle=False) as ar:
                keys = ("steps", "features", "foreground", "gripper", "background_candidates",
                        "selector_reusable", "processed_by_layer", "age_before", "kv_source_step",
                        "task_relevance_valid", "task_relevance_top120", "full_refresh_fallback")
                z = {k: ar[k] for k in keys}
            steps = z["steps"]
            if not np.array_equal(steps, np.arange(len(steps))):
                audit["invalid_steps"] += 1
                continue
            episode_rows = []
            source = {name: np.full((32, 256), -1, dtype=np.int32) for name in POLICIES}
            streak = np.zeros(256, dtype=np.int32)
            for t, step in enumerate(steps):
                d = decisions[int(step)]
                audit["decisions"] += 1
                eligible = z["selector_reusable"][t]
                streak = np.where(eligible, streak + 1, 0)
                static = eligible & (streak >= a.streak)
                base = z["processed_by_layer"][t]
                full = bool(d["full_refresh_decision"] or z["full_refresh_fallback"][t])
                ids = np.flatnonzero(eligible)
                order = np.array(sorted(ids, key=lambda k: (not static[k], -streak[k], k)), dtype=np.int32)
                masks = {}
                expansions = {name: np.zeros(32, dtype=np.int32) for name in POLICIES}
                if full:
                    masks = {name: np.ones((32, 256), dtype=bool) for name in POLICIES}
                else:
                    schedule = d.get("schedule")
                    if schedule is None or len(schedule) != 32 or not len(ids):
                        audit["invalid_steps"] += 1
                        continue
                    reconstructed = simulate_rows(ids, schedule)
                    audit["baseline_processed_mismatch"] += int(not np.array_equal(reconstructed, base))
                    masks["V2"] = base
                    budget = (~base).sum(axis=1).astype(np.int32)
                    keep_a = np.ones((32, 256), dtype=bool)
                    for layer in range(32): keep_a[layer, order[:int(budget[layer])]] = False
                    masks["KEEP_A"] = keep_a
                    audit["keep_a_count_mismatch"] += int(not np.array_equal((~keep_a).sum(axis=1), budget))
                    remaining = np.array([x for x in order if static[x] and keep_a[2, x]], dtype=np.int32)
                    expected_b100 = int(budget[2]) + len(remaining)
                    for pct, name in ((0.0, "B0"), (0.25, "B25"), (0.50, "B50"), (0.75, "B75"), (1.0, "B100")):
                        k = int(np.floor(pct * len(remaining)))
                        chosen = set(map(int, order[:int(budget[2])]))
                        chosen.update(map(int, remaining[:k]))
                        bmask = np.ones((32, 256), dtype=bool)
                        for layer in range(2, 32):
                            target = max(len(chosen), int(budget[layer]))
                            for idx in order:
                                if len(chosen) >= target: break
                                chosen.add(int(idx))
                            bmask[layer, list(chosen)] = False
                            expansions[name][layer] = max(0, len(chosen) - int(budget[layer]))
                        masks[name] = bmask
                    audit["keep_b_zero_mismatch"] += int(not np.array_equal(masks["B0"], masks["KEEP_A"]))
                    audit["b100_admission_mismatch"] += int(int((~masks["B100"][2]).sum()) != expected_b100)
                    counts = [int((~masks[name][layer]).sum()) for name in ("B0", "B25", "B50", "B75", "B100") for layer in ()]
                    for layer in range(32):
                        layer_counts = [int((~masks[name][layer]).sum()) for name in ("B0", "B25", "B50", "B75", "B100")]
                        audit["nonmonotonic_b_rows"] += int(any(x > y for x, y in zip(layer_counts, layer_counts[1:])))
                fggr = z["foreground"][t] | z["gripper"][t]
                relevant = z["task_relevance_top120"][t] if z["task_relevance_valid"][t] else np.zeros(256, dtype=bool)
                for name in POLICIES:
                    mask = masks[name]  # True means recomputed; false means retained/reused.
                    audit["protected_omission"] += int(np.any(~mask[:, fggr | relevant]))
                    audit["nesting_failures"] += sum(int(np.any((~mask[l]) & mask[l+1])) for l in range(31)) if name not in ("V2", "KEEP_A") else 0
                    src = source[name]
                    incoming = np.where(src >= 0, t - src, -1)
                    if name == "V2":
                        observed_age = z["age_before"][t]
                        ok = (src >= 0) & (observed_age >= 0)
                        audit["source_age_checked_rows"] += int(ok.sum())
                        audit["source_age_mismatch_rows"] += int(np.count_nonzero(incoming[ok] != observed_age[ok]))
                    kept = ~mask
                    ages = incoming[kept]
                    age_mean = float(np.mean(ages[ages >= 0])) if np.any(ages >= 0) else None
                    valid = kept & (src >= 0)
                    coords = np.argwhere(valid)
                    drift = None
                    if len(coords):
                        old = z["features"][src[valid], coords[:, 1]].astype(np.float32)
                        now = z["features"][t, coords[:, 1]].astype(np.float32)
                        den = np.linalg.norm(old, axis=1) * np.linalg.norm(now, axis=1)
                        dist = 1 - np.sum(old * now, axis=1) / np.maximum(den, 1e-12)
                        drift = float(np.mean(dist))
                    omissions = (~mask).sum(axis=1).astype(np.int32)
                    baseline_omitted = int((~base).sum())
                    episode_rows.append({"suite":suite,"task":task,"episode":path.stem,"partition":parts[(suite,task)],
                        "step":int(step),"policy":name,"static_count":int(static.sum()),"eligible_count":int(eligible.sum()),
                        "omitted":int(omissions.sum()),"baseline_omitted":baseline_omitted,
                        "additional_omitted":int(omissions.sum()-baseline_omitted),
                        "budget_expansions":";".join(map(str,expansions[name].tolist())),
                        "age_mean":age_mean,"source_drift_mean":drift,"layer_omissions":";".join(map(str,omissions.tolist()))})
                    src[mask] = t
                    if name == "V2":
                        observed_src = z["kv_source_step"][t]
                        sok = (src >= 0) & (observed_src >= 0)
                        audit["source_step_checked_rows"] += int(sok.sum())
                        audit["source_step_mismatch_rows"] += int(np.count_nonzero(src[sok] != observed_src[sok]))
            writer.writerows(episode_rows)
            outf.flush()
            os.fsync(outf.fileno())
            audit["episodes"] += 1
            write_json_atomic(audit_path, audit)
            done.add(path.stem)
            print(f"completed episode {audit['episodes']}/200: {suite}/{path.stem}; emitted {len(episode_rows)} decision-policy rows", flush=True)
    row_count = sum(1 for _ in csv.DictReader(final.open())) if final.exists() else 0
    if partial.exists():
        row_count += sum(1 for _ in csv.DictReader(partial.open()))
    expected = audit["decisions"] * len(POLICIES)
    audit["output_rows"] = row_count
    audit["expected_output_rows_for_processed_decisions"] = expected
    audit["output_rows_per_policy_check"] = row_count == expected
    audit["valid"] = not any(audit[k] for k in ("baseline_processed_mismatch","keep_a_count_mismatch","keep_b_zero_mismatch","nesting_failures","protected_omission","source_age_mismatch_rows","source_step_mismatch_rows","b100_admission_mismatch","nonmonotonic_b_rows","invalid_steps")) and row_count == expected
    if not a.episode_limit:
        if final.exists(): final.unlink()
        os.replace(partial, final)
        write_json_atomic(a.out / "mem03c_validation.json", audit)
    write_json_atomic(audit_path, audit)
    print(json.dumps(audit, indent=2), flush=True)

if __name__ == "__main__": main()
