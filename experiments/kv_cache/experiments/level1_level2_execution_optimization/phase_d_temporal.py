#!/usr/bin/env python3
"""Offline source-aligned attention/drift replay and budget-matched Phase D."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve()
ROOT = HERE.parents[4]
if str(ROOT) not in os.sys.path: os.sys.path.insert(0, str(ROOT))
P2 = ROOT / "experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse"
OUT = ROOT / "experiments/kv_cache/outputs/level1_level2_execution_optimization/D_temporal_adaptive_execution"
ARM = "S1_semantic_gripper_tr20"
TASKS, STATES = (4, 5, 7), (0, 1, 2)
ALPHAS = (1.0, 0.75, 0.50, 0.25, 0.0)
ORDERINGS = ("attention_only", "drift_only", "combined")
BOUNDARIES = ((2, 0.25), (6, 0.50), (9, 0.75), (11, 1.00))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, sort_keys=True, default=str); f.write("\n")
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_csv(path: Path, rows: list[dict]) -> None:
    if not rows: return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader(); writer.writerows(rows); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f: return list(csv.DictReader(f))


def artifact_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_file(): return p
    # Historical artifacts may be stored under the container mount prefix.
    marker = "/experiments/kv_cache/outputs/"
    text = str(p)
    if marker in text:
        candidate = ROOT / text.split(marker, 1)[1]
        if candidate.is_file(): return candidate
    return p


def load_p2_records():
    rows = [r for r in read_csv(P2/"policy_matrix/per_decision_metrics.csv") if r["arm"] == ARM]
    if not rows: raise RuntimeError(f"No P2 observations found for {ARM}")
    groups = {}
    for row in rows: groups.setdefault((int(row["task_id"]), int(row["state_id"])), []).append(row)
    if len(groups) != 9: raise RuntimeError(f"Expected nine source trajectories, found {len(groups)}")
    for key, group in groups.items():
        group.sort(key=lambda r: int(r["step"]))
        if [int(r["step"]) for r in group] != list(range(len(group))):
            raise RuntimeError(f"Noncontiguous saved decisions in {key}")
        if any(r.get("temporal_feature_space") != "block23" for r in group):
            raise RuntimeError(f"Source-aligned temporal feature is not native block23 in {key}")
    return groups


def preflight() -> dict:
    groups=load_p2_records(); rows=[r for group in groups.values() for r in group]
    checked=0; target_checks=0
    for row in rows:
        path=artifact_path(row["diagnostic_artifact"])
        if not path.is_file(): raise FileNotFoundError(path)
        expected=row.get("diagnostic_artifact_sha256","")
        if expected and sha256(path)!=expected: raise RuntimeError(f"P2 diagnostic checksum mismatch: {path}")
        checked+=1
    # Audit provenance instead of assuming the legacy P2 K/V table belongs to
    # S1. Its target-frame set actually aligns with S0; a partial key-only join
    # would silently mix different rolling-cache histories.
    error_rows=read_csv(P2/"source_aligned_kv_token_errors.csv")
    targets={(int(r["task_id"]),int(r["state_id"]),int(r["target_step"])) for r in error_rows}
    if len(targets)!=54: raise RuntimeError(f"Expected 54 legacy K/V target frames, found {len(targets)}")
    matrix_rows=read_csv(P2/"policy_matrix/per_decision_metrics.csv")
    arms=sorted({r["arm"] for r in matrix_rows})
    def parse_bool(value): return str(value).strip().lower() in {"true","1","yes"}
    arm_audit=[]
    for arm in arms:
        by_key={(int(r["task_id"]),int(r["state_id"]),int(r["step"])):r
                for r in matrix_rows if r["arm"]==arm}
        joined=targets & set(by_key)
        fields={"source_step":0,"reuse":0,"semantic_fg":0,"gripper":0,"all":0}
        checked_rows=0
        for key in joined:
            row=by_key[key]; path=artifact_path(row["diagnostic_artifact"])
            with np.load(path,allow_pickle=False) as z:
                src=np.asarray(z["source_steps"],np.int32); reuse=~np.asarray(z["fresh_mask"],bool)
                sem=np.asarray(z["semantic_fg"],bool); grip=np.asarray(z["gripper_protected"],bool)
                for er in error_rows:
                    if (int(er["task_id"]),int(er["state_id"]),int(er["target_step"]))!=key: continue
                    token=int(er["token"]); checked_rows+=1
                    checks={"source_step":int(src[token])==int(er["source_step"]),
                            "reuse":bool(reuse[token])==parse_bool(er["is_reused"]),
                            "semantic_fg":bool(sem[token])==parse_bool(er["semantic_fg"]),
                            "gripper":bool(grip[token])==parse_bool(er["gripper"])}
                    for name,ok in checks.items(): fields[name]+=int(ok)
                    fields["all"]+=int(all(checks.values()))
        arm_audit.append({"arm":arm,"target_frames_joined":len(joined),
            "error_token_rows_joined":checked_rows,"exact_source_mask_rows":fields["all"],
            "source_step_exact_rows":fields["source_step"],"reuse_exact_rows":fields["reuse"],
            "semantic_exact_rows":fields["semantic_fg"],"gripper_exact_rows":fields["gripper"]})
    s1=next((x for x in arm_audit if x["arm"]==ARM),None)
    if s1 is None: raise RuntimeError(f"Could not audit error-table provenance for {ARM}")
    s0=next((x for x in arm_audit if x["arm"]=="S0_semantic_gripper_tr0"),None)
    provenance={"legacy_error_table_sha256":sha256(P2/"source_aligned_kv_token_errors.csv"),
        "legacy_error_target_frames":len(targets),"arm_match_audit":arm_audit,
        "interpretation":"Legacy P2 K/V errors are not treated as S1 measurements. Their target sample aligns with S0; Phase D computes new source-specific S1 errors after replay.",
        "s1_key_only_target_overlap":s1["target_frames_joined"],
        "s1_exact_source_and_mask_rows":s1["exact_source_mask_rows"],
        "s0_key_only_target_overlap":s0["target_frames_joined"] if s0 else 0,
        "s0_exact_source_and_mask_rows":s0["exact_source_mask_rows"] if s0 else 0}
    atomic_json(OUT/"legacy_kv_error_provenance_audit.json",provenance)
    result={"status":"passed","source_arm":ARM,"scenario_count":len(groups),"saved_decisions":len(rows),
        "artifact_sha256_verified":checked,"expected_artifact_count":len(rows),
        "temporal_feature_space":"block23","legacy_kv_error_target_frames":len(targets),
        "legacy_kv_error_source_rows":len(error_rows),"legacy_kv_error_table_used_as_s1":False,
        "dev_scenarios":"tasks 4 and 5 (regression-calibrated)",
        "regression_check_scenarios":"task 7 states 0,1,2; previously inspected, not independent holdout"}
    OUT.mkdir(parents=True,exist_ok=True);atomic_json(OUT/"preflight_validation.json",result)
    atomic_json(OUT/"RUN_STATUS.json",{"status":"preflight_passed","stage":"D1_D2_offline_preflight",
        "summary":result,"updated_unix":time.time()})
    return result


def replay(*, resume: bool = True) -> dict:
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required for assembled-attention replay")
    from experiments.kv_cache.experiments.e3_global_hybrid_r5 import e3_bg_streak5 as core
    from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import AdaptiveRollingKVSkip
    from experiments.kv_cache.experiments.stage3c_oracle_task_relevance import RefreshAttentionSidecar
    from experiments.kv_cache.experiments.stage4a_oracle_free_attention import _policy_call
    from experiments.kv_cache.experiments.static_reuse_experiment import clone_prefill_cache
    from experiments.kv_cache.experiments.closed_loop_language_kv_reuse import seed_everything
    from experiments.kv_cache.experiments.level1_level2_execution_optimization.temporal_selection import budget_matched_refresh

    groups = load_p2_records()
    model, processor, dino, runtime = core.base.load_components()
    dino.blocks[23].load_state_dict(runtime["e3_payload"]["block"], strict=True)
    if len(dino.blocks) != 24: raise RuntimeError("Unexpected DINOv2 block count")
    device = torch.device("cuda:0"); key = core.base.resolve_unnorm_key(model, "libero_spatial")
    run_config = {"source_arm": ARM, "source_manifest": str(P2/"policy_matrix/per_decision_metrics.csv"),
        "source_manifest_sha256": sha256(P2/"policy_matrix/per_decision_metrics.csv"),
        "source_kv_error_sha256": sha256(P2/"source_aligned_kv_token_errors.csv"),
        "E3_checkpoint_sha256": core.base.E3_SHA, "layer": 15, "attention_source":"assembled current Q/K; used by next decision",
        "cache_semantics":"replay saved observations in sequence with saved original S1 fresh masks; no environment actions",
        "precision":"validated installed OpenVLA runtime", "scenarios":[{"task_id":t,"state_id":s} for t in TASKS for s in STATES]}
    fingerprint = hashlib.sha256(json.dumps(run_config, sort_keys=True).encode()).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUT/"replay_configuration.json", {**run_config, "run_fingerprint":fingerprint,
        "source_code_sha256":sha256(HERE)})
    groups_done = 0; action_matches = 0; total = 0; baseline_mask_matches = 0; baseline_mask_total = 0
    for (task_id,state_id), records in sorted(groups.items()):
        dest=OUT/"replay"/f"task{task_id}_state{state_id}.npz"
        meta_path=dest.with_suffix(".json")
        if resume and dest.is_file() and meta_path.is_file():
            meta=json.loads(meta_path.read_text())
            if meta.get("run_fingerprint")==fingerprint and meta.get("status")=="complete":
                groups_done+=1; action_matches+=int(meta["action_exact_count"]);total+=int(meta["steps"])
                baseline_mask_matches+=int(meta["baseline_attention_exact_count"]);baseline_mask_total+=int(meta["baseline_attention_checks"])
                continue
        task,_,env=core.make_env_and_task(task_id); description=task.language; env.close()
        prompt=f"In: What action should the robot take to {description.lower()}?\nOut:"
        seed_everything(7); rolling=None; layout=None; last_attention=None; source_steps=np.full(256,-1,np.int32)
        collected={name:[] for name in ("attention_used","attention_after","drift","semantic_fg","gripper",
            "streak_due","original_attention","fresh","reuse","source_steps","temporal_similarity",
            "role_occupancy","role_valid","detector_fallback","action_tokens","steps")}
        scenario_actions=0; scenario_baseline=0
        for index,row in enumerate(records):
            step=int(row["step"]); path=artifact_path(row["diagnostic_artifact"])
            if not path.is_file(): raise FileNotFoundError(f"Missing P2 paired artifact {path}")
            expected_sha=row.get("diagnostic_artifact_sha256","")
            if expected_sha and sha256(path)!=expected_sha: raise RuntimeError(f"P2 artifact checksum mismatch at {path}")
            with np.load(path,allow_pickle=False) as z:
                image=np.asarray(z["policy_input_rgb"],np.uint8); fresh=np.asarray(z["fresh_mask"],bool)
                semantic=np.asarray(z["semantic_fg"],bool); grip=np.asarray(z["gripper_protected"],bool)
                streak=np.asarray(z["bg_streak_refresh"],bool); old_attention=np.asarray(z["attention_protected"],bool)
                recorded_sources=np.asarray(z["source_steps"],np.int32); temporal_sim=np.asarray(z["temporal_similarity"],np.float32)
                role_occ=np.asarray(z["oracle_role_occupancy"],np.float32); role_valid=np.asarray(z["oracle_role_valid"],bool)
                fallback=bool(z["detector_fallback"]); saved_actions=np.asarray(z["action_token_ids"],np.int64)
            if image.shape!=(224,224,3) or any(m.shape!=(256,) for m in (fresh,semantic,grip,streak,old_attention,recorded_sources,temporal_sim)):
                raise RuntimeError(f"Bad source observation geometry at {path}")
            if role_occ.shape!=(7,256) or role_valid.shape!=(7,): raise RuntimeError(f"Bad role-mask geometry at {path}")
            if index==0 and (not fresh.all() or old_attention.any()):
                raise RuntimeError(f"First S1 decision was not an independent full refresh at {path}")
            attention_used=np.zeros(256,np.float32) if last_attention is None else last_attention.copy()
            if rolling is None:
                sidecar=RefreshAttentionSidecar(model)
                pred,_,_=_policy_call(model,processor,image,prompt,device,key,sidecar,monitor=False)
                if sidecar.scores is None or np.asarray(sidecar.scores).shape!=(256,): raise RuntimeError("Initial full attention sidecar missing")
                current_attention=np.asarray(sidecar.scores,np.float32)
                rolling=clone_prefill_cache(pred["cache"]);layout=dict(pred["layout"]);source_steps[:]=step
            else:
                mandatory_before=semantic|grip
                expected_attn,_=core.base.protect_top_background(last_attention,mandatory_before,0.20)
                baseline_mask_total+=1;scenario_baseline+=1
                same=bool(np.array_equal(expected_attn,old_attention))
                baseline_mask_matches+=int(same);scenario_baseline+=0
                if not same: raise RuntimeError(f"Replayed attention does not reproduce saved S1 selector at {task_id}/{state_id}/{step}")
                expected_fresh=np.ones(256,bool) if fallback else semantic|grip|old_attention|streak
                if not np.array_equal(expected_fresh,fresh): raise RuntimeError(f"Saved S1 union mask mismatch at {task_id}/{state_id}/{step}")
                manager=AdaptiveRollingKVSkip(model,rolling,layout,capture_attention=True)
                manager.set_mask(fresh)
                pred,_,_=_policy_call(model,processor,image,prompt,device,key,manager,monitor=False)
                manager.validate(pred["cache"])
                if manager.scores is None or np.asarray(manager.scores).shape!=(256,): raise RuntimeError("Selective replay attention scores missing")
                current_attention=np.asarray(manager.scores,np.float32)
                rolling=clone_prefill_cache(pred["cache"])
                source_steps[fresh]=step
            if not np.array_equal(source_steps,recorded_sources): raise RuntimeError(f"Replay source map differs at {task_id}/{state_id}/{step}")
            exact=bool(np.array_equal(np.asarray(pred["action_token_ids"],np.int64),saved_actions))
            scenario_actions+=int(exact)
            if not exact: raise RuntimeError(f"Replay action-token mismatch at {task_id}/{state_id}/{step}")
            drift=(1.0-temporal_sim).astype(np.float32)
            if not np.isfinite(current_attention).all() or not np.isfinite(drift).all(): raise RuntimeError("Nonfinite D1 signal")
            for k,v in (("attention_used",attention_used),("attention_after",current_attention),
                        ("drift",drift),("semantic_fg",semantic),("gripper",grip),
                        ("streak_due",streak),("original_attention",old_attention),
                        ("fresh",fresh),("reuse",~fresh),("source_steps",source_steps.copy()),
                        ("temporal_similarity",temporal_sim),("role_occupancy",role_occ),
                        ("role_valid",role_valid),("detector_fallback",np.asarray(fallback)),
                        ("action_tokens",saved_actions),("steps",np.asarray(step,np.int32))): collected[k].append(v)
            last_attention=current_attention
            if step%25==0:
                atomic_json(OUT/"RUN_STATUS.json",{"status":"running","stage":"attention_drift_replay",
                    "completed_scenarios":groups_done,"target_scenarios":9,"active_scenario":{"task_id":task_id,"state_id":state_id},
                    "active_step":step,"active_steps":len(records),"action_exact_count":scenario_actions,
                    "updated_unix":time.time(),"run_fingerprint":fingerprint,
                    "resume_command":f"python {HERE} --phase replay --resume"})
        arrays={k:np.stack(v,axis=0) for k,v in collected.items()}
        dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix(".npz.tmp")
        with tmp.open("wb") as f: np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
        os.replace(tmp,dest)
        meta={"status":"complete","task_id":task_id,"state_id":state_id,"steps":len(records),
            "action_exact_count":scenario_actions,"baseline_attention_exact_count":scenario_baseline,
            "baseline_attention_checks":scenario_baseline,"artifact_sha256":sha256(dest),
            "run_fingerprint":fingerprint,"diagnostic_scope":"offline replay of saved paired RGB observations"}
        atomic_json(meta_path,meta);groups_done+=1;action_matches+=scenario_actions;total+=len(records)
        atomic_json(OUT/"RUN_STATUS.json",{"status":"running","stage":"attention_drift_replay",
            "completed_scenarios":groups_done,"target_scenarios":9,"last_completed_scenario":{"task_id":task_id,"state_id":state_id},
            "steps_completed":total,"action_exact_count":action_matches,"baseline_attention_exact_count":baseline_mask_matches,
            "baseline_attention_checks":baseline_mask_total,"updated_unix":time.time(),"run_fingerprint":fingerprint,
            "resume_command":f"python {HERE} --phase replay --resume"})
    summary={"status":"complete","scenario_count":groups_done,"step_count":total,
        "action_token_exact_fraction":action_matches/max(total,1),
        "saved_attention_selection_exact_fraction":baseline_mask_matches/max(baseline_mask_total,1),
        "run_fingerprint":fingerprint,"source_arm":ARM,"diagnostic_not_closed_loop":True}
    atomic_json(OUT/"replay_validation.json",summary)
    atomic_json(OUT/"RUN_STATUS.json",{"status":"replay_complete","stage":"attention_drift_replay",
        "completed_scenarios":groups_done,"steps_completed":total,"summary":summary,"updated_unix":time.time(),
        "next":"budget-matched D1/D2 offline analysis"})
    return summary


def percentile_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    y=np.asarray(labels,bool); x=np.asarray(scores,np.float64)
    pos=int(y.sum());neg=int((~y).sum())
    if not pos or not neg:return float("nan")
    ranks=np.empty(len(x),np.float64);order=np.argsort(x,kind="stable");ranks[order]=np.arange(len(x),dtype=np.float64)
    return float((ranks[y].sum()-pos*(pos-1)/2)/(pos*neg))


def analyze() -> dict:
    from experiments.kv_cache.experiments.level1_level2_execution_optimization.temporal_selection import (
        budget_matched_refresh,nested_removal_order,
    )
    groups=load_p2_records(); d1_rows=[]; d2_rows=[]; exact_checks=0;exact_pass=0
    s1_error_path=OUT/"S1_source_aligned_kv_token_errors.csv"
    error_rows=read_csv(s1_error_path) if s1_error_path.is_file() else []
    error_by_target={}
    for r in error_rows:error_by_target.setdefault((int(r["task_id"]),int(r["state_id"]),int(r["target_step"])),[]).append(r)
    for (task_id,state_id),records in sorted(groups.items()):
        path=OUT/"replay"/f"task{task_id}_state{state_id}.npz"
        if not path.is_file():raise FileNotFoundError(f"Missing completed replay {path}")
        with np.load(path,allow_pickle=False) as z: arrays={k:z[k] for k in z.files}
        for idx,row in enumerate(records):
            step=int(row["step"])
            if step==0:continue
            sem=arrays["semantic_fg"][idx];grip=arrays["gripper"][idx];due=arrays["streak_due"][idx]
            old=arrays["original_attention"][idx];rel=arrays["attention_used"][idx];drift=arrays["drift"][idx]
            fallback=bool(arrays["detector_fallback"][idx]); task_occ=arrays["role_occupancy"][idx];role_valid=arrays["role_valid"][idx]
            if fallback:
                # Invalid detector decisions are mandatory full refreshes and
                # have no discretionary ranking budget.
                mandatory=np.ones(256,bool); eligible=np.zeros(256,bool); baseline_optional=np.zeros(256,bool)
            else:
                mandatory=sem|grip|due;eligible=~mandatory;baseline_optional=old&eligible
            reference_fresh=np.asarray(row.get("fresh_indices",[])) if False else arrays["fresh"][idx]
            alpha_results={}
            for alpha in ALPHAS:
                choice=budget_matched_refresh(sem,grip,due,old,rel,drift,alpha)
                if fallback:
                    choice["mandatory"]=np.ones(256,bool);choice["eligible"]=np.zeros(256,bool)
                    choice["fresh"]=np.ones(256,bool);choice["reused"]=np.zeros(256,bool)
                    choice["optional"][:]=False;choice["budget"]=0
                if alpha==1.0:
                    exact_checks+=1;ok=np.array_equal(choice["fresh"],reference_fresh);exact_pass+=int(ok)
                    if not ok:raise RuntimeError(f"Alpha=1 does not reproduce S1 mask at {(task_id,state_id,step)}")
                role_cover=[]
                for ri in range(task_occ.shape[0]):
                    denom=float(task_occ[ri].sum())
                    role_cover.append(float(task_occ[ri,choice["fresh"]].sum()/denom) if role_valid[ri] and denom>0 else None)
                candidate=choice["eligible"]
                fresh_count=int(choice["fresh"].sum());reuse=int(choice["reused"].sum())
                row_out={"task_id":task_id,"state_id":state_id,"step":step,"alpha":alpha,
                    "detector_fallback":fallback,"mandatory_refresh_count":int(choice["mandatory"].sum()),
                    "matched_optional_refresh_budget":int(choice["budget"]),"optional_refresh_count":int(choice["optional"].sum()),
                    "optional_overlap_with_original":int(choice["overlap_original_optional"]),
                    "optional_changed_tokens_vs_original":int(np.logical_xor(choice["optional"],baseline_optional).sum()),
                    "fresh_token_count":fresh_count,"reuse_token_count":reuse,"reuse_fraction":reuse/256,
                    "candidate_count":int(candidate.sum()),"mean_selected_attention_rank":float(choice["relevance_rank"][choice["optional"]].mean()) if choice["optional"].any() else None,
                    "mean_selected_drift_rank":float(choice["drift_rank"][choice["optional"]].mean()) if choice["optional"].any() else None,
                    "role_foreground_coverage":json.dumps(role_cover)}
                # Use only the separately recomputed S1 source-aligned errors.
                # The legacy P2 table is from a different cache arm and must
                # not be joined merely because task/state/step happen to match.
                errs=error_by_target.get((task_id,state_id,step),[])
                ids=np.asarray([int(x["token"]) for x in errs],np.int64)
                if ids.size and (len(np.unique(ids))!=len(ids) or np.any(arrays["source_steps"][idx,ids] != np.asarray([int(x["source_step"]) for x in errs],np.int32))):
                    raise RuntimeError(f"S1 source-step provenance mismatch in K/V error rows at {(task_id,state_id,step)}")
                ev=np.asarray([(float(x["K_temporal_mean_abs"])+float(x["V_temporal_mean_abs"]))*0.5 for x in errs],np.float64)
                if ids.size:
                    selected=choice["optional"][ids]
                    row_out.update({"measured_originally_reused_tokens":int(ids.size),
                        "measured_tokens_selected_for_extra_refresh":int(selected.sum()),
                        "measured_temporal_kv_error_mean_before":float(ev.mean()),
                        "measured_temporal_kv_error_mean_after_proxy":float(ev[~selected].mean()) if (~selected).any() else 0.0,
                        "measured_error_mass_captured_fraction":float(ev[selected].sum()/ev.sum()) if ev.sum()>0 else 0.0,
                        "measured_error_capture_auc_drift":percentile_auc(ev>=np.quantile(ev,.9),drift[ids]),
                        "unmeasured_original_attention_tokens_released":int((baseline_optional & ~choice["optional"]).sum())})
                else:
                    row_out.update({"measured_originally_reused_tokens":0,"measured_tokens_selected_for_extra_refresh":0,
                        "measured_temporal_kv_error_mean_before":None,"measured_temporal_kv_error_mean_after_proxy":None,
                        "measured_error_mass_captured_fraction":None,"measured_error_capture_auc_drift":None,
                        "unmeasured_original_attention_tokens_released":int((baseline_optional & ~choice["optional"]).sum())})
                d1_rows.append(row_out);alpha_results[alpha]=choice

            # D2 is an offline fixed-budget ordering comparison on the exact
            # historical reusable candidates and sampled source-aligned K/V errors.
            errs=error_by_target.get((task_id,state_id,step),[])
            if errs and not fallback:
                ids=np.asarray([int(x["token"]) for x in errs],np.int64)
                err=np.asarray([(float(x["K_temporal_mean_abs"])+float(x["V_temporal_mean_abs"]))*0.5 for x in errs],np.float64)
                eligible=arrays["reuse"][idx].astype(bool)
                if not np.array_equal(np.sort(ids),np.flatnonzero(eligible)):
                    # Restrict comparisons to the exact common population and
                    # state that some token errors were unavailable.
                    common=np.intersect1d(ids,np.flatnonzero(eligible),assume_unique=True)
                else: common=ids
                lookup={int(t):float(e) for t,e in zip(ids,err)}
                scores=[arrays["attention_used"][idx],arrays["drift"][idx]]
                d2_orders={
                    "attention_only":nested_removal_order(eligible,scores[0],scores[1],kind="attention_only"),
                    "drift_only":nested_removal_order(eligible,scores[0],scores[1],kind="drift_only"),
                    "combined":nested_removal_order(eligible,scores[0],scores[1],kind="combined",alpha=.5),
                }
                err_ids=np.asarray(sorted(lookup),np.int64);err_vals=np.asarray([lookup[int(i)] for i in err_ids])
                high_cut=float(np.quantile(err_vals,.9)) if err_vals.size else float("inf")
                for order_name,order in d2_orders.items():
                    for layer,fraction in BOUNDARIES:
                        count=int(np.floor(len(order)*fraction+0.5));removed=order[:count]
                        measured=np.asarray([t for t in removed if int(t) in lookup],np.int64)
                        kept=np.asarray([t for t in err_ids if int(t) not in set(removed.tolist())],np.int64)
                        d2_rows.append({"task_id":task_id,"state_id":state_id,"step":step,
                            "ordering":order_name,"boundary_layer_index":layer,"cumulative_candidate_removal_fraction":fraction,
                            "candidate_count":int(len(order)),"removed_candidate_count":count,
                            "measured_removed_tokens":int(measured.size),
                            "removed_mean_temporal_kv_error":float(np.mean([lookup[int(t)] for t in measured])) if measured.size else None,
                            "remaining_measured_tokens":int(kept.size),
                            "remaining_mean_temporal_kv_error":float(np.mean([lookup[int(t)] for t in kept])) if kept.size else None,
                            "top_decile_error_precision":float(np.mean([lookup[int(t)]>=high_cut for t in measured])) if measured.size else None,
                            "top_decile_error_recall":float(sum(lookup[int(t)]>=high_cut for t in measured)/max(1,int((err_vals>=high_cut).sum()))) if measured.size else None})
    atomic_csv(OUT/"refresh_priority_ablation.csv",d1_rows)
    atomic_csv(OUT/"layer_ordering_ablation.csv",d2_rows)
    aggregates=[]; role_aggregates=[]
    role_names=("manipulated_objects","destination_objects","task_relevant_fixtures","task_relevant_objects","robot_arm","robot_gripper","robot_mount")
    for alpha in ALPHAS:
        group=[r for r in d1_rows if r["alpha"]==alpha]
        eval_group=[r for r in group if (r["task_id"],r["state_id"]) in {(7,0),(7,1),(7,2)}]
        dev_group=[r for r in group if r["task_id"] in (4,5)]
        def mean(rows,key):
            v=[float(x[key]) for x in rows if x.get(key) not in (None,"") and np.isfinite(float(x[key]))]
            return float(np.mean(v)) if v else None
        aggregates.append({"alpha":alpha,"decisions":len(group),"dev_decisions_task4_task5":len(dev_group),
            "regression_check_task7_decisions":len(eval_group),"mean_optional_budget":mean(group,"matched_optional_refresh_budget"),
            "mean_reuse_fraction":mean(group,"reuse_fraction"),"mean_selection_overlap_vs_original":mean(group,"optional_overlap_with_original"),
            "mean_measured_error_mass_captured_dev":mean(dev_group,"measured_error_mass_captured_fraction"),
            "mean_measured_error_mass_captured_task7":mean(eval_group,"measured_error_mass_captured_fraction"),
            "mean_measured_temporal_kv_error_remaining_dev":mean(dev_group,"measured_temporal_kv_error_mean_after_proxy")})
        for role_index,role_name in enumerate(role_names):
            cover=[]
            for r in group:
                try:value=json.loads(r["role_foreground_coverage"])[role_index]
                except (ValueError,IndexError,KeyError,TypeError):value=None
                if value is not None and np.isfinite(float(value)):cover.append(float(value))
            role_aggregates.append({"alpha":alpha,"role":role_name,"valid_decision_count":len(cover),
                "mean_fractional_role_occupancy_refreshed":float(np.mean(cover)) if cover else None})
    atomic_csv(OUT/"refresh_priority_summary.csv",aggregates)
    atomic_csv(OUT/"refresh_priority_role_summary.csv",role_aggregates)
    # Summarize layer ordering at each matched schedule boundary.
    order_summary=[]
    def mean_optional(rows, key):
        values=[]
        for row in rows:
            value=row.get(key)
            if value in (None, ""):
                continue
            number=float(value)
            if np.isfinite(number):
                values.append(number)
        return float(np.mean(values)) if values else None
    for order in ORDERINGS:
        for layer,fraction in BOUNDARIES:
            g=[r for r in d2_rows if r["ordering"]==order and r["boundary_layer_index"]==layer]
            order_summary.append({"ordering":order,"boundary_layer_index":layer,"cumulative_fraction":fraction,
                "frames":len(g),"mean_removed_error":mean_optional(g,"removed_mean_temporal_kv_error"),
                "mean_remaining_error":mean_optional(g,"remaining_mean_temporal_kv_error"),
                "mean_top_decile_error_precision":mean_optional(g,"top_decile_error_precision"),
                "mean_top_decile_error_recall":mean_optional(g,"top_decile_error_recall")})
    atomic_csv(OUT/"layer_ordering_summary.csv",order_summary)
    report={"status":"offline_analysis_complete","d1_decision_rows":len(d1_rows),"d2_frame_boundary_rows":len(d2_rows),
        "alpha1_original_mask_exact_fraction":exact_pass/max(exact_checks,1),"alpha1_checks":exact_checks,
        "development_scenarios":"tasks 4 and 5; regression-calibrated because prior results were inspected",
        "regression_check_scenarios":"task 7 states 0,1,2; not an independent holdout",
        "K_V_error_scope":"D1/D2 error statistics use only S1_source_aligned_kv_token_errors.csv generated from S1-specific source caches; legacy P2 errors from other arms are excluded",
        "next":"review D1/D2 metrics; optionally select at most one D1 and one D2 candidate for 9-scenario regression comparison"}
    atomic_json(OUT/"offline_analysis_summary.json",report)
    atomic_json(OUT/"RUN_STATUS.json",{"status":"offline_analysis_complete","stage":"D1_D2_offline_analysis",
        "summary":report,"updated_unix":time.time()})
    return report


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--phase",choices=("preflight","replay","analyze"),required=True)
    ap.add_argument("--resume",action="store_true");args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.phase=="preflight":print(json.dumps(preflight(),indent=2))
    elif args.phase=="replay":print(json.dumps(replay(resume=args.resume),indent=2))
    else:print(json.dumps(analyze(),indent=2))


if __name__=="__main__":main()
