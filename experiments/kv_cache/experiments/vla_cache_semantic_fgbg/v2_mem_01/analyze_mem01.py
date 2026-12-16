#!/usr/bin/env python3
"""CPU-only analysis of PassiveObserver V2-MEM-01 records.

The source NPZ files must contain one row per decision and the schema documented
in the V2-MEM-01 execution plan. Episode, not patch/decision, is the resampling
unit for uncertainty intervals.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

CATS = {0: "GRIPPER", 1: "FOREGROUND", 2: "RELEVANT_BACKGROUND", 3: "BACKGROUND"}
CAT_IDS = tuple(CATS)
SENSITIVITY_CUTOFFS = (0.01, 0.025, 0.05, 0.10)
STREAK_BINS = ((1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 9, "5-9"), (10, 10**9, "10+"))


def read_json(path):
    with Path(path).open() as f:
        return json.load(f)


def npz_array(z, key, shape=None, dtype=None):
    if key not in z:
        raise ValueError(f"required array missing: {key}")
    a = np.asarray(z[key])
    if shape is not None and a.shape != shape:
        raise ValueError(f"{key} has shape {a.shape}; expected {shape}")
    if dtype is not None:
        a = a.astype(dtype, copy=False)
    return a


def cosine_dist(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    sim = np.divide(np.sum(a * b, axis=-1), den, out=np.full(den.shape, np.nan, np.float32), where=den > 1e-12)
    return np.clip(1.0 - sim, 0.0, 2.0)


def bootstrap_ci(values, seed=20261215, n_boot=5000):
    """Percentile CI for equal-episode means; values are one estimate per episode."""
    x = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if x.size == 0:
        return (float("nan"), float("nan"), float("nan"), 0)
    rng = np.random.default_rng(seed)
    sims = np.mean(rng.choice(x, size=(n_boot, x.size), replace=True), axis=1)
    return float(np.mean(x)), float(np.quantile(sims, .025)), float(np.quantile(sims, .975)), int(x.size)


def summarize_by_episode(rows, value_key, group_keys, output):
    groups = sorted({tuple(r[k] for k in group_keys) for r in rows}, key=str)
    for g in groups:
        sel = [r for r in rows if tuple(r[k] for k in group_keys) == g]
        eps = {}
        for r in sel:
            eps.setdefault(r["episode"], []).append(float(r[value_key]))
        epmeans = [float(np.mean(v)) for v in eps.values() if np.isfinite(v).any()]
        m, lo, hi, n = bootstrap_ci(epmeans)
        output.append(dict(zip(group_keys, g), episodes=n, pooled_samples=len(sel),
                           equal_episode_mean=m, ci95_low=lo, ci95_high=hi))


def records_by_episode(records):
    out={}
    for r in records: out.setdefault(r["episode"],[]).append(r)
    return out


def dump_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore", lineterminator="\n")
        w.writeheader(); w.writerows(rows)


def load_records(memory_root, episode_root):
    memory_root, episode_root = Path(memory_root), Path(episode_root)
    records, warnings = [], []
    for ep_path in sorted(episode_root.glob("*.json")):
        ep = read_json(ep_path)
        task, state = int(ep["task_id"]), int(ep["initial_state_id"])
        episode = f"{task}_{state}"
        folder = memory_root / episode
        paths = sorted(folder.glob("*.npz"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem)
        if not paths:
            warnings.append(f"no NPZ records for {episode}: {folder}")
            continue
        ledger = {int(d["policy_decision"]): d for d in ep.get("decisions", [])}
        prev_features = None
        prev_age_after = None
        streak = np.zeros(256, np.int32)
        for seq, path in enumerate(paths):
            try:
                decision = int(path.stem)
            except ValueError:
                decision = seq
            if decision not in ledger:
                warnings.append(f"{episode} NPZ decision {decision} absent from episode ledger")
            drow = ledger.get(decision, {})
            full = bool(drow.get("full_refresh_decision", decision == 0))
            fallback = bool(drow.get("full_refresh_fallback", False))
            with np.load(path, allow_pickle=False) as z:
                f = npz_array(z, "features", (256, 1024), np.float32)
                scores = npz_array(z, "scores")
                if scores.ndim != 2 or scores.shape[1] != 256:
                    raise ValueError(f"scores shape {scores.shape}, expected [Q,256]")
                cats = npz_array(z, "categories", (256,), np.uint8)
                processed = npz_array(z, "processed_by_layer", (32, 256), bool)
                age_capture_before = npz_array(z, "age_before", (32, 256), np.int32)
                age_a = npz_array(z, "age_after", (32, 256), np.int32)
                src_drift = npz_array(z, "source_relative_cosine_distance", (32, 256), np.float32)
                layer_rows = npz_array(z, "layer_hidden_rows", (32,), np.int32)
                fg = npz_array(z, "foreground", (256,), bool)
                grip = npz_array(z, "gripper", (256,), bool)
                bgcand = npz_array(z, "background_candidates", (256,), bool)
                taskrel = npz_array(z, "task_relevant_background", (256,), bool)
                reusable = npz_array(z, "selector_reusable", (256,), bool)
                d_adj_saved = npz_array(z, "consecutive_cosine_distance", (256,), np.float32)
            if not np.isin(cats, [0, 1, 2, 3, 255]).all():
                raise ValueError(f"unexpected category id in {path}")
            # Raw semantic-FG and gripper masks may overlap; gripper takes priority
            # only in the mutually exclusive analytical category assignment.
            if np.any(taskrel & ~bgcand) or np.any(reusable & ~bgcand):
                raise ValueError(f"overlapping/inconsistent selector masks in {path}")
            # PassiveObserver's raw age_before is t-source_step (an observation-time
            # counter). For pre-decision cache age use the last committed post-decision
            # age: decision t starts at prior age_after, then increments only if reused.
            # Initial pre-decision ages have no source and are unknown (-1).
            age_b = (np.full((32,256),-1,np.int32) if prev_age_after is None
                     else prev_age_after.copy())
            selected = processed
            if np.any(age_a[selected] != 0):
                warnings.append(f"source-age reset violation {episode}/{decision}")
            # `age_after` is computed from decision_index - source_step after the
            # current selection. For reused rows, source_step is unchanged, so
            # age_after equals this decision's raw captured age_before. It does
            # not equal prior age_after + 1 until comparing against the *next*
            # decision's capture. The latter check below validates that increment.
            if np.any(age_a[~selected] != age_capture_before[~selected]):
                warnings.append(f"source-age reuse consistency violation {episode}/{decision}")
            if prev_age_after is not None:
                known_age = age_b >= 0
                if known_age.any() and not np.array_equal(age_capture_before[known_age], age_b[known_age] + 1):
                    warnings.append(f"raw observer age convention mismatch {episode}/{decision}")
            d_adj = np.full(256, np.nan, np.float32) if prev_features is None else cosine_dist(f, prev_features)
            known = np.isfinite(d_adj_saved)
            if prev_features is not None and known.any() and not np.allclose(d_adj[known], d_adj_saved[known], atol=2e-3, rtol=2e-2):
                warnings.append(f"adjacent-distance mismatch {episode}/{decision}: max abs {np.nanmax(np.abs(d_adj[known]-d_adj_saved[known])):.4g}")
            # The recorded categories are used for transitions; the observer also saves the masks
            # that permit a strict priority-encoding check.
            expected = np.full(256, 255, np.uint8)
            if not (full or fallback):
                expected[bgcand] = 3
                expected[taskrel] = 2
            expected[fg] = 1
            expected[grip] = 0
            if not np.array_equal(expected, cats):
                warnings.append(f"category priority-mask mismatch {episode}/{decision}")
            # State/run metadata comes from the canonical episode ledger.
            if decision == 0:
                streak[:] = 0
            records.append(dict(episode=episode, task=task, state=state, decision=decision,
                                features=f, scores=scores.astype(np.float32), categories=cats,
                                processed=processed, age_before=age_b, age_after=age_a,
                                src_drift=src_drift, layer_rows=layer_rows, d_adj=d_adj,
                                fg=fg, grip=grip, bgcand=bgcand, taskrel=taskrel,
                                reusable=reusable, full=full, fallback=fallback,
                                age_capture_before=age_capture_before,
                                streak_before=streak.copy(), path=str(path)))
            streak = np.where(cats == 3, streak + 1, 0)
            prev_features = f.copy()
            prev_age_after = age_a.copy()
    return records, warnings


def analyze(records, outdir, bootstrap=5000):
    outdir = Path(outdir); figdir = outdir / "figures"; figdir.mkdir(parents=True, exist_ok=True)
    if not records:
        raise ValueError("no PassiveObserver records found")
    # Calibrate the one binary changed cutoff from transitions in state-0 episodes only.
    cal_chunks=[]
    for seq in records_by_episode(records).values():
        seq.sort(key=lambda x:x["decision"])
        for prev,cur in zip(seq,seq[1:]):
            if cur["state"]==0 and cur["decision"]==prev["decision"]+1:
                m=(prev["categories"]!=255)&np.isfinite(cur["d_adj"])
                if m.any(): cal_chunks.append(cur["d_adj"][m])
    cal = np.concatenate(cal_chunks) if cal_chunks else np.asarray([],np.float32)
    primary_cutoff = float(np.quantile(cal[np.isfinite(cal)], .95)) if np.isfinite(cal).any() else float("nan")
    cutoffs = (primary_cutoff,) + SENSITIVITY_CUTOFFS
    rows_a, rows_transition, rows_b, rows_c, rows_d, rows_causes, rows_e, rows_neighbor = [], [], [], [], [], [], [], []
    category_transition = Counter()
    by_episode_dist = {}
    # A: adjacent feature changes, category is from t-1.
    ordered = {}
    for r in records: ordered.setdefault(r["episode"], []).append(r)
    for episode, seq in ordered.items():
        seq.sort(key=lambda x: x["decision"])
        for prev, cur in zip(seq, seq[1:]):
            if cur["decision"] != prev["decision"] + 1: continue
            cats0, cats1, dist = prev["categories"], cur["categories"], cur["d_adj"]
            transition_split = "calibration" if cur["state"] == 0 else "heldout"
            for a, b in zip(cats0, cats1):
                # Category 255 marks unavailable bootstrap/fallback labels.
                if int(a) == 255 or int(b) == 255:
                    continue
                category_transition[(transition_split, int(a), int(b))] += 1
            for cid, name in CATS.items():
                m = (cats0 == cid) & np.isfinite(dist)
                if not m.any(): continue
                for cut in cutoffs:
                    rows_a.append(dict(episode=episode, task=cur["task"], state=cur["state"],
                                       split="calibration" if cur["state"] == 0 else "heldout",
                                       category=name, cutoff=cut, population=int(m.sum()),
                                       absolute_updates=int(np.sum(dist[m] > cut)),
                                       normalized_update_rate=float(np.mean(dist[m] > cut)),
                                       mean_cosine_distance=float(np.mean(dist[m])),
                                       median_cosine_distance=float(np.median(dist[m]))))
                by_episode_dist.setdefault((episode, name), []).extend(dist[m].tolist())
            # B: background run ending at prev; observe change and membership in cur.
            streak = prev["streak_before"] + (prev["categories"] == 3)
            for lo, hi, label in STREAK_BINS:
                m = (prev["categories"] == 3) & (streak >= lo) & (streak <= hi) & np.isfinite(dist)
                if m.any():
                    known_cur = m & (cur["categories"] != 255)
                    n_known = int(known_cur.sum())
                    rows_b.append(dict(episode=episode, task=cur["task"], state=cur["state"],
                                       split="calibration" if cur["state"] == 0 else "heldout",
                                       streak_bin=label, n=int(m.sum()), n_known_current_category=n_known,
                                       future_change_probability=float(np.mean(dist[m] > primary_cutoff)),
                                       future_mean_distance=float(np.mean(dist[m])),
                                       continued_background_probability=(float(np.mean(cur["categories"][known_cur] == 3)) if n_known else float("nan"))))
    transition_totals = Counter()
    for (split, a, b), n in sorted(category_transition.items()):
        transition_totals[(split, a)] += n
    for (split, a, b), n in sorted(category_transition.items()):
        rows_transition.append(dict(split=split, from_category=CATS.get(a,"UNKNOWN"),
                                    to_category=CATS.get(b,"UNKNOWN"), count=n,
                                    from_category_count=transition_totals[(split,a)],
                                    row_probability=n / transition_totals[(split,a)]))
    # C/D: decisions by layer and category, with actual physical update booleans.
    for r in records:
        for layer in range(32):
            for cid, name in CATS.items():
                # Drift at t is attributed to the semantic category at t-1.
                epseq=ordered[r["episode"]]
                prior=next((q for q in epseq if q["decision"]==r["decision"]-1),None)
                cat_now=prior["categories"] if prior is not None else np.full(256,255,np.uint8)
                m=(cat_now==cid)
                if not m.any(): continue
                age_all=r["age_before"][layer,m]
                age=age_all[age_all>=0]
                after=r["age_after"][layer,m]
                drift=r["src_drift"][layer,m]
                proc=r["processed"][layer,m]
                # D assignment is current feature vs previous observation; first decision unknown.
                valid_change=np.isfinite(r["d_adj"][m])
                changed=valid_change & (r["d_adj"][m] > primary_cutoff)
                for changed_flag, recomputed, label in ((True,True,"changed_recomputed"),(True,False,"changed_reused"),(False,True,"stable_recomputed"),(False,False,"stable_reused")):
                    n=int(np.sum(valid_change & (changed==changed_flag)&(proc==recomputed)))
                    rows_d.append(dict(episode=r["episode"],task=r["task"],state=r["state"],split="calibration" if r["state"]==0 else "heldout",layer=layer,category=name,cell=label,count=n))
                cause_masks={"semantic_foreground":r["fg"],"gripper":r["grip"],
                             "task_relevance":r["taskrel"],"layer_schedule":r["reusable"] & r["processed"][layer],
                             "full_refresh_or_fallback":np.full(256,r["full"] or r["fallback"],bool)}
                changed_recomp=np.zeros(256,bool); stable_recomp=np.zeros(256,bool)
                changed_recomp[m]=valid_change & changed & proc
                stable_recomp[m]=valid_change & ~changed & proc
                for cause,mask in cause_masks.items():
                    rows_causes.append(dict(episode=r["episode"],task=r["task"],state=r["state"],layer=layer,category=name,cause=cause,
                        changed_recomputed=int(np.sum(changed_recomp[m] & mask[m])),stable_recomputed=int(np.sum(stable_recomp[m] & mask[m]))))
                adj = r["d_adj"][m]
                drift_valid = drift[np.isfinite(drift)]
                adj_valid = adj[np.isfinite(adj)]
                rows_c.append(dict(episode=r["episode"],task=r["task"],state=r["state"],layer=layer,category=name,
                                   n=int(m.sum()),n_age_before_known=int(age.size),
                                   n_source_relative_drift_known=int(drift_valid.size),n_adjacent_drift_known=int(adj_valid.size),
                                   mean_age_before=float(np.mean(age)) if age.size else float("nan"),p95_age_before=float(np.quantile(age,.95)) if age.size else float("nan"),
                                   mean_age_after=float(np.mean(after)),mean_source_relative_drift=float(np.mean(drift_valid)) if drift_valid.size else float("nan"),
                                   median_source_relative_drift=float(np.median(drift_valid)) if drift_valid.size else float("nan"),
                                   mean_adjacent_drift=float(np.mean(adj_valid)) if adj_valid.size else float("nan"),fallback=r["fallback"],full_refresh=r["full"]))
        # E: changed/refresh group invalidation simulation, grouped in native 16x16 grid.
        valid_drift=np.isfinite(r["d_adj"])
        changed=valid_drift & (r["d_adj"]>primary_cutoff)
        refresh=np.any(r["processed"],axis=0)
        # 4-neighbour co-change on the native 16x16 patch grid. Each decision
        # contributes only pairs where both feature distances are finite.
        cg=changed.reshape(16,16); vg=valid_drift.reshape(16,16)
        pair_specs=((cg[:,:-1],cg[:,1:],vg[:,:-1],vg[:,1:]),
                    (cg[:-1,:],cg[1:,:],vg[:-1,:],vg[1:,:]))
        n_pairs=n_both=0; expected_sum=0.0
        for ca,cb,va,vb in pair_specs:
            valid_pair=va & vb
            if not valid_pair.any(): continue
            xa=ca[valid_pair]; xb=cb[valid_pair]
            n=int(valid_pair.sum()); both=int(np.sum(xa & xb))
            expected=float(np.mean(xa)*np.mean(xb))
            n_pairs+=n; n_both+=both; expected_sum+=expected*n
        if n_pairs:
            rows_neighbor.append(dict(episode=r["episode"],task=r["task"],state=r["state"],
                                      split="calibration" if r["state"]==0 else "heldout",
                                      valid_neighbor_pairs=n_pairs,both_changed_pairs=n_both,
                                      observed_pair_cochange_probability=n_both/n_pairs,
                                      expected_independent_pair_probability=expected_sum/n_pairs,
                                      cochange_excess=(n_both-expected_sum)/n_pairs))
        for g in (1,2,4):
            # Unique contiguous tiles on the native 16x16 grid.
            gids=np.empty((16,16),np.int32)
            z=0
            for rr in range(0,16,g):
                for cc in range(0,16,g): gids[rr:rr+g,cc:cc+g]=z; z+=1
            flat_gid=gids.reshape(-1)
            for gid in range(z):
                m=flat_gid==gid
                if not m.any(): continue
                group_changed = bool(changed[m].any())
                valid_group = int(valid_drift[m].sum()) > 0
                hypothetical_stable = int(np.sum(valid_drift[m] & ~changed[m])) if group_changed else 0
                actual_refreshed = int(np.sum(refresh[m]))
                actual_stable_refreshed = int(np.sum(valid_drift[m] & ~changed[m] & refresh[m]))
                rows_e.append(dict(episode=r["episode"],task=r["task"],state=r["state"],split="calibration" if r["state"]==0 else "heldout",
                                   group_size=g,group_id=gid,category_mix=";".join(sorted({CATS.get(int(c),"UNKNOWN") for c in r["categories"][m]})),
                                   patches=int(m.sum()),valid_drift_patches=int(valid_drift[m].sum()),
                                   valid_group=valid_group,any_patch_changed=group_changed,
                                   hypothetical_group_refresh=(group_changed if valid_group else None),
                                   hypothetical_stable_members_invalidated=hypothetical_stable,
                                   invalidated_by_any_layer=bool(refresh[m].any()),
                                   actual_refreshed_members=actual_refreshed,
                                   actual_stable_patches_recomputed=actual_stable_refreshed,
                                   changed_patches=int(changed[m].sum())))
    dump_csv(outdir/"mem01a_update_frequency.csv", rows_a)
    dump_csv(outdir/"mem01a_category_transitions.csv", rows_transition)
    dump_csv(outdir/"mem01b_background_persistence.csv", rows_b)
    dump_csv(outdir/"mem01c_age_drift.csv", rows_c)
    dump_csv(outdir/"mem01d_changed_recomputed.csv", rows_d)
    dump_csv(outdir/"mem01d_refresh_causes.csv", rows_causes)
    dump_csv(outdir/"mem01e_group_granularity.csv", rows_e)
    dump_csv(outdir/"mem01e_neighbor_cooccurrence.csv", rows_neighbor)
    # Compact summary uses per-episode means and cluster bootstrap.
    summary={"experiment_id":"V2-MEM-01","calibration_states":[0],"heldout_states":[1,2],
             "primary_change_cutoff_p95_state0":primary_cutoff,"sensitivity_cutoffs":list(SENSITIVITY_CUTOFFS),
             "episodes":len(ordered),"decisions":len(records),"categories":CATS,
             "age_convention":"Observer raw age_before=t-source_step is retained as age_capture_before; analyzed pre-decision age is prior decision age_after (unknown at first decision). Post-decision reused age increments by one; recomputed age resets to zero.",
             "limitations":["Results describe the nine regression scenarios only.","Feature drift is a proxy, not proof of KV equivalence.","The group analysis is an offline tiled invalidation simulation."],
             "mem01a":{},"mem01b":{},"mem01c":{},"mem01d":{},"mem01e":{}}
    for split, states in (("calibration",{0}),("heldout",{1,2})):
        summary["mem01a"][split]={}
        for name in CATS.values():
            ep_rates=[]
            for ep,seq in ordered.items():
                if not seq or seq[0]["state"] not in states: continue
                vals=[]
                for prev,cur in zip(seq,seq[1:]):
                    if cur["decision"] != prev["decision"]+1: continue
                    m=(prev["categories"]==list(CATS.keys())[list(CATS.values()).index(name)]) & np.isfinite(cur["d_adj"])
                    if m.any(): vals.extend((cur["d_adj"][m]>primary_cutoff).astype(float).tolist())
                if vals: ep_rates.append(float(np.mean(vals)))
            m,lo,hi,n=bootstrap_ci(ep_rates)
            summary["mem01a"][split][name]={"equal_episode_update_rate":m,"ci95":[lo,hi],"episodes":n}
    summary["mem01b"]={}
    for split in ("calibration","heldout"):
        summary["mem01b"][split]={}
        for _,_,label in STREAK_BINS:
            selected=[r for r in rows_b if r["split"]==split and r["streak_bin"]==label]
            by_ep={}
            for r in selected:
                ep=by_ep.setdefault(r["episode"],{"n":0,"changed":0.0,"known":0,"continued":0.0,"drift_weighted":0.0})
                ep["n"]+=r["n"]
                ep["changed"]+=r["future_change_probability"]*r["n"]
                ep["known"]+=r["n_known_current_category"]
                if r["n_known_current_category"]:
                    ep["continued"]+=r["continued_background_probability"]*r["n_known_current_category"]
                ep["drift_weighted"]+=r["future_mean_distance"]*r["n"]
            change_rates=[x["changed"]/x["n"] for x in by_ep.values() if x["n"]]
            retain_rates=[x["continued"]/x["known"] for x in by_ep.values() if x["known"]]
            drift_means=[x["drift_weighted"]/x["n"] for x in by_ep.values() if x["n"]]
            cm,cl,ch,cn=bootstrap_ci(change_rates); rm,rl,rh,rn=bootstrap_ci(retain_rates)
            summary["mem01b"][split][label]={
                "episodes":len(by_ep),"patch_transition_pairs":int(sum(x["n"] for x in by_ep.values())),
                "known_current_category_pairs":int(sum(x["known"] for x in by_ep.values())),
                "future_change_probability_equal_episode":cm,"future_change_probability_ci95":[cl,ch],
                "continued_background_probability_equal_episode":rm,"continued_background_probability_ci95":[rl,rh],
                "future_mean_cosine_distance_equal_episode":float(np.mean(drift_means)) if drift_means else None,
                "episodes_for_change_ci":cn,"episodes_for_retention_ci":rn}
    summary["mem01d"]={"stable_recomputed_patch_decision_count":int(sum(r["count"] for r in rows_d if r["cell"]=="stable_recomputed")),
                       "changed_reused_patch_decision_count":int(sum(r["count"] for r in rows_d if r["cell"]=="changed_reused")),
                       "attribution_note":"Exact overlap attribution requires observer masks; this summary does not infer causal reasons from row counts."}
    summary["mem01e"]={"group_sizes":{str(g):int(256//(g*g)) for g in (1,2,4)},"records":len(rows_e),"by_split":{},"neighbor_cooccurrence_by_split":{},
                       "note":"Counterfactual group refresh triggers when any member has finite feature drift above the development-calibrated cutoff; stable finite-drift members in that group are hypothetical amplification. Actual per-token any-layer refresh is reported separately. Groups without finite drift are excluded from trigger denominators."}
    for split in ("calibration","heldout"):
        summary["mem01e"]["by_split"][split]={}
        for g in (1,2,4):
            rows=[r for r in rows_e if r["group_size"]==g and r["split"]==split and r["valid_group"]]
            episode_rates=[]
            for ep in sorted({r["episode"] for r in rows}):
                er=[r for r in rows if r["episode"]==ep]
                episode_rates.append(float(np.mean([bool(r["hypothetical_group_refresh"]) for r in er])))
            mean,lo,hi,n=bootstrap_ci(episode_rates)
            summary["mem01e"]["by_split"][split][str(g)]={
                "valid_group_decisions":len(rows),"episode_count":len(episode_rates),
                "changed_group_fraction_equal_episode":mean,"changed_group_fraction_ci95":[lo,hi],
                "mean_hypothetical_stable_members_per_group_decision":(float(np.mean([r["hypothetical_stable_members_invalidated"] for r in rows])) if rows else None),
                "actual_stable_members_recomputed":int(sum(r["actual_stable_patches_recomputed"] for r in rows))}
        summary["mem01e"]["neighbor_cooccurrence_by_split"][split]={}
        nrows=[r for r in rows_neighbor if r["split"]==split]
        by_episode={}
        for r in nrows:
            ep=by_episode.setdefault(r["episode"],{"n":0,"both":0,"expected":0.0})
            ep["n"]+=r["valid_neighbor_pairs"]; ep["both"]+=r["both_changed_pairs"]
            ep["expected"]+=r["expected_independent_pair_probability"]*r["valid_neighbor_pairs"]
        observed=[v["both"]/v["n"] for v in by_episode.values() if v["n"]]
        expected=[v["expected"]/v["n"] for v in by_episode.values() if v["n"]]
        excess=[o-e for o,e in zip(observed,expected)]
        om,ol,oh,on=bootstrap_ci(observed); em,el,eh,en=bootstrap_ci(expected); xm,xl,xh,xn=bootstrap_ci(excess)
        summary["mem01e"]["neighbor_cooccurrence_by_split"][split]={
            "episodes":len(by_episode),"valid_neighbor_pairs":int(sum(v["n"] for v in by_episode.values())),
            "observed_cochange_probability_equal_episode":om,"observed_ci95":[ol,oh],
            "independence_expected_probability_equal_episode":em,"expected_ci95":[el,eh],
            "excess_over_independence_equal_episode":xm,"excess_ci95":[xl,xh],
            "episodes_for_ci":xn}
    (outdir/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    make_figures(rows_a, rows_b, rows_c, rows_d, rows_e, rows_neighbor, figdir, primary_cutoff)
    spatial_heatmaps(records, figdir)
    return summary


def make_figures(a,b,c,d,e,neighbors,figdir,cutoff):
    from html import escape
    colors=["#3274a1","#e1812c","#3a923a","#c03d3e"]
    def svg(name,title,labels,series,ylabel):
        width,height=900,440; left,top,plotw,ploth=190,65,650,300
        vals=[v for _,arr in series for v in arr if np.isfinite(v)] or [1.]
        ymax=max(vals)*1.12 or 1.; parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><rect width="100%" height="100%" fill="white"/><text x="20" y="30" font-size="18" font-family="sans-serif">{escape(title)}</text><text x="8" y="55" font-size="12">{escape(ylabel)}</text>']
        for i,label in enumerate(labels):
            y=top+i*ploth/max(1,len(labels)); parts.append(f'<text x="8" y="{y+14}" font-size="12" font-family="sans-serif">{escape(str(label))}</text>')
            bw=plotw/max(1,len(series))*.72
            for j,(slabel,arr) in enumerate(series):
                value=float(arr[i]) if i<len(arr) and np.isfinite(arr[i]) else 0.
                x=left+j*plotw/max(1,len(series)); bh=max(0,value/ymax*14)
                parts.append(f'<rect x="{x:.1f}" y="{y+j*18:.1f}" width="{max(1,bw):.1f}" height="14" fill="{colors[j%len(colors)]}"/><text x="{x+bw+4:.1f}" y="{y+j*18+12:.1f}" font-size="10">{value:.3g}</text>')
        yleg=top+ploth+28
        for j,(label,_) in enumerate(series):
            parts.append(f'<rect x="{left+j*160}" y="{yleg}" width="12" height="12" fill="{colors[j%len(colors)]}"/><text x="{left+j*160+17}" y="{yleg+11}" font-size="11">{escape(label)}</text>')
        parts.append('</svg>');(figdir/name).write_text(''.join(parts))
    cats=list(CATS.values())
    for split in ("calibration","heldout"):
        vals=[]
        for name in cats:
            rows=[r["normalized_update_rate"] for r in a if r["category"]==name and r["cutoff"]==cutoff and r["split"]==split]
            vals.append(float(np.mean(rows)) if rows else 0.)
        svg(f"mem01a_{split}.svg",f"MEM-01A update rate — {split}; cutoff={cutoff:.5g}",cats,[("normalized rate",vals)],"Changed patch observation proportion")
    labels=[x[2] for x in STREAK_BINS]
    for field,name in (("future_mean_distance","mem01b_persistence.svg"),("continued_background_probability","mem01b_background_retention.svg")):
        vals=[]
        for label in labels:
            rows=[r[field] for r in b if r["streak_bin"]==label and r["state"] in (1,2)]
            vals.append(float(np.mean(rows)) if rows else 0.)
        svg(name,"MEM-01B future outcome by BACKGROUND streak (held-out)",labels,[(field,vals)],field)
    age_vals=[]
    for cat in cats:
        age_vals.append([float(np.mean([r["mean_age_before"] for r in c if r["category"]==cat and r["state"] in (1,2) and r["layer"]==l])) if any(r["category"]==cat and r["state"] in (1,2) and r["layer"]==l for r in c) else 0. for l in range(32)])
    svg("mem01c_age_by_layer.svg","MEM-01C mean KV age by layer and category (held-out)",[f"layer {i}" for i in range(32)],list(zip(cats,age_vals)),"Mean age before update")
    if d:
        cells=["changed_recomputed","changed_reused","stable_recomputed","stable_reused"]
        series=[]
        for cell in cells:
            series.append((cell,[sum(r["count"] for r in d if r["category"]==cat and r["cell"]==cell and r["state"] in (1,2)) for cat in cats]))
        svg("mem01d_changed_recomputed.svg","MEM-01D changed/recomputed classes (held-out)",cats,series,"Patch-layer decisions")
    if e:
        labels=[f"{g}×{g}" for g in (1,2,4)]
        vals=[float(np.mean([r["hypothetical_stable_members_invalidated"] for r in e if r["group_size"]==g and r["state"] in (1,2) and r["valid_group"]])) if any(r["group_size"]==g and r["state"] in (1,2) and r["valid_group"] for r in e) else 0. for g in (1,2,4)]
        svg("mem01e_grouping.svg","MEM-01E hypothetical stable-member amplification by group size (held-out)",labels,[("stable members",vals)],"Stable finite-drift members in changed group")
    if neighbors:
        labels=["calibration","held-out"]
        obs=[];exp=[]
        for split in labels:
            rows=[r for r in neighbors if r["split"]==split]
            byep={}
            for r in rows:
                v=byep.setdefault(r["episode"],[0,0,0.0]);v[0]+=r["valid_neighbor_pairs"];v[1]+=r["both_changed_pairs"];v[2]+=r["expected_independent_pair_probability"]*r["valid_neighbor_pairs"]
            obs.append(float(np.mean([v[1]/v[0] for v in byep.values() if v[0]])) if byep else 0.)
            exp.append(float(np.mean([v[2]/v[0] for v in byep.values() if v[0]])) if byep else 0.)
        svg("mem01e_neighbor_cooccurrence.svg","MEM-01E neighboring feature changes vs independence",labels,[("observed co-change",obs),("independence expected",exp)],"Probability adjacent patches both exceed drift cutoff")


def spatial_heatmaps(records, figdir):
    """Held-out 16x16 spatial summaries in native patch geometry (pure SVG)."""
    from html import escape
    acc={k:np.zeros(256,np.float64) for k in ("drift","persistence","refresh","age")}
    cnt={k:np.zeros(256,np.int64) for k in acc}
    for seq in records_by_episode(records).values():
        seq.sort(key=lambda r:r["decision"])
        for prev,cur in zip(seq,seq[1:]):
            if cur["state"] not in (1,2) or cur["decision"]!=prev["decision"]+1: continue
            dist=cur["d_adj"]; valid=np.isfinite(dist)
            acc["drift"][valid]+=dist[valid];cnt["drift"][valid]+=1
            known=(prev["categories"]!=255)&(cur["categories"]!=255)
            acc["persistence"][known]+=(prev["categories"][known]==cur["categories"][known])
            cnt["persistence"][known]+=1
        for r in seq:
            if r["state"] not in (1,2): continue
            acc["refresh"]+=r["processed"].mean(axis=0);cnt["refresh"]+=1
            age=r["age_before"].astype(float);known=age>=0
            acc["age"]+=np.where(known,age,0).sum(axis=0);cnt["age"]+=known.sum(axis=0)
    grids={k:np.divide(acc[k],cnt[k],out=np.full(256,np.nan),where=cnt[k]>0).reshape(16,16) for k in acc}
    specs=[("drift","mem01_spatial_mean_consecutive_feature_drift_heldout.svg","Mean consecutive feature drift (cosine distance)"),
           ("persistence","mem01_spatial_semantic_category_persistence_heldout.svg","Semantic category persistence"),
           ("refresh","mem01_spatial_kv_refresh_frequency_heldout.svg","Actual KV refresh frequency (averaged over 32 layers)"),
           ("age","mem01_spatial_mean_kv_age_heldout.svg","Mean conventional pre-decision KV age")]
    for key,filename,title in specs:
        a=grids[key];vals=a[np.isfinite(a)];lo=float(vals.min()) if vals.size else 0.;hi=float(vals.max()) if vals.size else 1.
        if hi<=lo:hi=lo+1e-12
        cell=28;left=80;top=84;width=left+16*cell+20;height=top+16*cell+55
        parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><rect width="100%" height="100%" fill="white"/>',
               f'<text x="12" y="26" font-family="sans-serif" font-size="17">{escape(title)}</text>',
               '<text x="12" y="48" font-family="sans-serif" font-size="12">HELD-OUT only: LIBERO Spatial initial states 1–2; native 16×16 patch grid</text>',
               '<text x="12" y="65" font-family="sans-serif" font-size="10">No interpolation/smoothing. White cells indicate unavailable observations.</text>']
        for rr in range(16):
            for cc in range(16):
                v=a[rr,cc];q=0. if not np.isfinite(v) else float(np.clip((v-lo)/(hi-lo),0,1))
                rgb=(int(239-190*q),int(247-151*q),int(255-75*q));color="#%02x%02x%02x"%rgb
                parts.append(f'<rect x="{left+cc*cell}" y="{top+rr*cell}" width="{cell}" height="{cell}" fill="{color}" stroke="white" stroke-width="1"/>')
        parts.append(f'<text x="{left}" y="{top+16*cell+22}" font-family="sans-serif" font-size="11">min={lo:.5g}   max={hi:.5g}</text></svg>')
        (Path(figdir)/filename).write_text(''.join(parts))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--memory-root",required=True,help="folder containing V2-E3-Gripper/{task}_{state}/{decision}.npz")
    p.add_argument("--episode-root",required=True,help="folder containing task_state episode JSON ledgers")
    p.add_argument("--out",required=True)
    args=p.parse_args()
    records,warnings=load_records(args.memory_root,args.episode_root)
    summary=analyze(records,args.out)
    (Path(args.out)/"validation.json").write_text(json.dumps({"valid":not warnings,"warnings":warnings,"records":len(records),"episodes":summary["episodes"],"decisions":summary["decisions"]},indent=2)+"\n")
    if warnings:
        print("validation warnings:",len(warnings))
        for w in warnings[:30]: print(" -",w)
    print(json.dumps({"episodes":summary["episodes"],"decisions":summary["decisions"],"cutoff":summary["primary_change_cutoff_p95_state0"]},indent=2))


if __name__=="__main__": main()
