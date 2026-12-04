#!/usr/bin/env python3
"""Resumable artifact audit and recorded-action LIBERO reconstruction.

This is an offline diagnostic utility. It never asks OpenVLA for an action and
never changes any model/checkpoint. Replay applies only actions recorded by the
published BG-streak experiment.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
REPO = Path("/opt/openvla")
OUT = ROOT / "experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/failure_diagnosis"
BASE = ROOT / "experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5"
BG = BASE / "bg_streak5"
SCENARIOS = ((4, 0), (4, 1), (4, 2), (7, 2), (7, 0), (5, 2))
THRESHOLD_DIRS = {
    "0.409": BG,
    "0.475": BG / "threshold_sweep/threshold_0p475",
    "0.500": BG / "threshold_sweep/threshold_0p500",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, sort_keys=True, default=str)
        f.write("\n"); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def digest_array(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def inventory() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    files = []
    for p in sorted(BASE.rglob("*")):
        if p.is_file() and (p.suffix in {".json", ".csv", ".npz", ".yaml", ".md"}):
            try:
                files.append({"path": str(p), "bytes": p.stat().st_size,
                              "sha256": sha256(p) if p.suffix in {".json", ".csv", ".yaml", ".md"} else None})
            except OSError as e:
                files.append({"path": str(p), "error": str(e)})
    episode_rows = []
    for tau, root in THRESHOLD_DIRS.items():
        for tid, sid in SCENARIOS:
            p = root / "episodes" / f"task{tid}_state{sid}.json"
            if not p.exists():
                episode_rows.append({"threshold": tau, "task_id": tid, "state_id": sid, "present": False})
                continue
            d = json.loads(p.read_text()); records = d.get("records", [])
            episode_rows.append({"threshold": tau, "task_id": tid, "state_id": sid, "present": True,
                "status": d.get("status"), "success": d.get("success"), "steps": len(records),
                "run_fingerprint": d.get("run_fingerprint"),
                "record_fields": sorted(records[0]) if records else [],
                "has_policy_actions": bool(records) and all("policy_action" in r for r in records),
                "has_env_actions": bool(records) and all("env_action" in r for r in records),
                "has_rgb_hashes": bool(records) and all("policy_rgb_sha256" in r for r in records),
                "has_full_masks": bool(records) and all("semantic_fg_indices" in r and "reused_indices" in r for r in records),
                "has_attention": bool(records) and all("attention_scores" in r for r in records),
                "has_simulator_state": bool(records) and all("pre_action_sim_state" in r for r in records)})
    npz_counts = {}
    for p in BASE.glob("diagnostic_records/*/*/*.npz"):
        npz_counts[p.parent.parent.name] = npz_counts.get(p.parent.parent.name, 0) + 1
    q = json.loads((BASE / "task_query_manifest.json").read_text())
    result = {
        "status": "inventory_complete", "created_unix": time.time(),
        "reference_head": "5ed18e746185944b5c2b7da57fd50c9c31e62fbf",
        "published_parent_commits": {"four_arm_r5": "ba7302e398621a9760facbbf09954d8f0901b478",
            "bg_streak5": "24b6582918c5736b5e0dd3c4a533314e2d187922",
            "threshold_sweep": "1e90fca5f88b4697a8851401a06e1e4e00929c7f"},
        "configurations": episode_rows, "diagnostic_npz_counts_by_arm": npz_counts,
        "queries": q, "file_inventory": files,
        "critical_availability_note": "Original four-arm R5 NPZ captures contain RGB, simulator state, segmentation, fractional role masks, score maps and cache decisions. BG-streak episode JSONs contain actions, source indices, streaks, and masks but not RGB/state hashes or tensor captures; recorded-action replay is needed before BG-streak-specific mechanistic claims.",
    }
    atomic_json(OUT / "artifact_inventory.json", result)
    return result


def reconstruct(*, smoke: bool = False):
    # Import the exact previously validated simulator and labeling utilities.
    sys.path.insert(0, str(REPO)); sys.path.insert(0, str(ROOT))
    from experiments.kv_cache.experiments.e3_global_hybrid_r5 import run as base
    from experiments.kv_cache.experiments.closed_loop_language_kv_reuse import seed_everything
    from experiments.kv_analysis.experiments.extract_libero_image import DEFAULT_STEP_ACTION
    from experiments.kv_cache.experiments.oracle_foreground_mask import rendered_label_mapping
    from experiments.kv_cache.experiments.trackb_talk2dino_siglip.training_v2_dense.masks import geometry_from_transform
    from transformers import AutoProcessor
    from experiments.kv_cache.experiments.trackb_talk2dino_native.run_libero_e2 import resolve_cached_vla_snapshot

    seed_everything(7)
    snapshot, model_revision = resolve_cached_vla_snapshot()
    processor = AutoProcessor.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=True)
    geometry = geometry_from_transform(processor.image_processor)
    output_root = OUT / "smoke_reconstruction" if smoke else OUT / "reconstructed"
    validation_path = OUT / "smoke_reconstruction_validation.json" if smoke else OUT / "reconstruction_validation.json"
    validation = {"status": "running", "geometry": geometry, "openvla_revision": model_revision, "episodes": [],
                   "source": "recorded BG-streak policy_action; converted with validated OpenVLA gripper normalization/inversion"}
    atomic_json(validation_path, validation)
    from experiments.kv_cache.experiments.trackb_talk2dino_siglip.transfer_validation.libero_demo_ground_truth import (
        parse_bddl_roles, add_instruction_named_fixtures, grid_masks)
    from libero.libero import get_libero_path

    threshold_dirs = {"0.409": THRESHOLD_DIRS["0.409"]} if smoke else THRESHOLD_DIRS
    scenarios = SCENARIOS[:1] if smoke else SCENARIOS
    for tau, episode_root in threshold_dirs.items():
        for tid, sid in scenarios:
            src = episode_root / "episodes" / f"task{tid}_state{sid}.json"
            if not src.exists():
                validation["episodes"].append({"threshold": tau, "task_id": tid, "state_id": sid, "status": "missing source episode"})
                continue
            episode = json.loads(src.read_text())
            dest = output_root / f"tau_{tau.replace('.', 'p')}" / f"task{tid}_state{sid}"
            manifest_path = dest / "manifest.json"
            if manifest_path.exists():
                previous = json.loads(manifest_path.read_text())
                if previous.get("source_sha256") == sha256(src) and previous.get("status") == "complete":
                    reference_frame=BASE/"diagnostic_records/e3_global_r5"/f"task{tid}_state{sid}"/"0000.npz"
                    parity_ok=True
                    if reference_frame.exists() and previous.get("records"):
                        with np.load(reference_frame,allow_pickle=False) as old, np.load(previous["records"][0]["path"],allow_pickle=False) as new:
                            parity_ok=np.array_equal(old["raw_observation_rgb"],new["raw_rgb"]) and np.array_equal(old["pre_action_sim_state"],new["pre_action_state"])
                    if parity_ok:
                        validation["episodes"].append(previous)
                        continue
                    print(f"Invalidating prior reconstruction with failed initial-state/image parity: {tau} task{tid}/state{sid}",flush=True)
            # Match the original rollout's seed-before-environment-construction order.
            seed_everything(7)
            task, states, env = base.make_env_and_task(tid)
            try:
                env.reset(); obs = env.set_init_state(states[sid])
                state_hash = digest_array(np.asarray(states[sid]))
                expected_state_hash = base.hashlib.sha256(np.asarray(states[sid]).tobytes()).hexdigest()
                mapping = rendered_label_mapping(env.env.model.instances_to_ids)
                for _ in range(10):
                    obs, _, done, _ = env.step(DEFAULT_STEP_ACTION)
                    if done: raise RuntimeError("environment terminated during ten settling steps")
                from pathlib import Path as P
                bddl_path = P(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
                bddl_roles = parse_bddl_roles(bddl_path); add_instruction_named_fixtures(bddl_roles, task.language)
                dest.mkdir(parents=True, exist_ok=True)
                rows=[]; prior_hashes=[]
                records_to_replay = episode["records"][:3] if smoke else episode["records"]
                for step, rec in enumerate(records_to_replay):
                    if int(rec.get("step", -1)) != step: raise RuntimeError(f"nonsequential source record at {step}")
                    raw = np.asarray(obs["agentview_image"], dtype=np.uint8)
                    seg = np.asarray(obs["agentview_segmentation_instance"])
                    if seg.ndim == 3: seg = seg[..., 0]
                    roles, instances, union_valid = grid_masks(seg, [n for _,n in sorted(mapping.items())], bddl_roles, geometry)
                    policy = base.policy_image_from_observation(obs, True)
                    state = base.get_state_vector(env)
                    env_action = base._action_for_env({"policy_action": rec["policy_action"]})
                    rid = f"{step:04d}.npz"; out = dest / rid
                    np.savez_compressed(out, raw_rgb=raw, policy_rgb=np.asarray(policy,dtype=np.uint8),
                        instance_segmentation=seg.astype(np.int32), pre_action_state=state,
                        role_occupancy=np.stack([roles.get(k,np.zeros(256,np.float32)) for k in (
                            "manipulated_objects","destination_objects","task_relevant_fixtures",
                            "task_relevant_objects","robot_arm","robot_gripper","robot_mount")]),
                        union_valid=union_valid.astype(np.float32),
                        env_action=np.asarray(env_action,dtype=np.float32))
                    rgb_hash=digest_array(raw); state_vec_hash=digest_array(state)
                    prior_hashes.append(rgb_hash)
                    rows.append({"step":step,"path":str(out),"rgb_sha256":rgb_hash,
                        "policy_rgb_sha256":digest_array(policy),"sim_state_sha256":state_vec_hash,
                        "recorded_policy_action":rec["policy_action"],"reconstructed_env_action":env_action.tolist(),
                        "recorded_tokens":rec.get("action_token_ids"),"recorded_done_after_action":rec.get("done_after_action"),
                        "source_threshold":tau,"role_patch_mass":{k:float(v.sum()) for k,v in roles.items()}})
                    obs, _, done, _ = env.step(env_action.tolist())
                    rows[-1]["replay_done_after_action"] = bool(done)
                    if done and step + 1 < len(records_to_replay):
                        raise RuntimeError(f"reconstructed episode terminated early after recorded step {step}")
                    if step % 10 == 0 or step + 1 == len(records_to_replay):
                        atomic_json(OUT / "RUN_STATUS.json", {"stage":"recorded_action_reconstruction",
                            "status":"running", "active":{"threshold":tau,"task_id":tid,"state_id":sid,
                            "step":step+1,"total_steps":len(episode["records"])},
                            "completed_reconstructions":len(validation["episodes"]), "updated_unix":time.time()})
                status = "complete" if len(rows)==len(episode["records"]) and not smoke else "smoke_partial" if smoke else "incomplete"
                terminal_expected = bool(episode["records"][-1].get("done_after_action", False)) if episode["records"] else False
                terminal_match = bool(done) == terminal_expected
                first_frame_reference = BASE / "diagnostic_records/e3_global_r5" / f"task{tid}_state{sid}" / "0000.npz"
                first_rgb_match = first_state_match = None
                if first_frame_reference.exists() and rows:
                    with np.load(first_frame_reference,allow_pickle=False) as ref, np.load(rows[0]["path"],allow_pickle=False) as cur:
                        first_rgb_match = bool(np.array_equal(ref["raw_observation_rgb"],cur["raw_rgb"]))
                        first_state_match = bool(np.array_equal(ref["pre_action_sim_state"],cur["pre_action_state"]))
                summary={"status":status,"threshold":tau,"task_id":tid,"state_id":sid,
                    "steps":len(rows),"recorded_steps":len(episode["records"]),"source_success":episode.get("success"),
                    "replay_done":bool(done),"source_sha256":sha256(src),"initial_state_sha256":expected_state_hash,
                    "initial_state_hash_check":state_hash==expected_state_hash,"task_name":task.name,
                    "terminal_flag_matches_source":terminal_match,"initial_rgb_exact_match_against_r5_capture":first_rgb_match,
                    "initial_state_exact_match_against_r5_capture":first_state_match,
                    "instruction":task.language,"settling_steps":10,"seed":7,
                    "rgb_hashes_available_in_source_records":all("policy_rgb_sha256" in r for r in episode["records"]),
                    "rgb_sequence_sha256":hashlib.sha256("".join(prior_hashes).encode()).hexdigest(),
                    "records":rows}
                atomic_json(manifest_path,summary)
                validation["episodes"].append({k:v for k,v in summary.items() if k!="records"})
                validation["status"]="running"; atomic_json(validation_path,validation)
            except Exception as exc:
                validation["episodes"].append({"threshold":tau,"task_id":tid,"state_id":sid,
                    "status":"failed","error":repr(exc),"source":str(src)})
                validation["status"]="running"; atomic_json(validation_path,validation)
                raise
            finally: env.close()
    validation["status"]="smoke_passed" if smoke and validation["episodes"] and validation["episodes"][0].get("status")=="smoke_partial" else "complete" if all(x.get("status")=="complete" for x in validation["episodes"]) else "incomplete"
    atomic_json(validation_path,validation)
    return validation


def analyze_reconstruction():
    """Join replayed fractional role labels with immutable episode decisions."""
    import statistics
    OUT.mkdir(parents=True, exist_ok=True)
    role_names = ("manipulated_objects", "destination_objects", "task_relevant_fixtures",
                  "task_relevant_objects", "robot_arm", "robot_gripper", "robot_mount")
    rec_rows, summary_rows, transition_rows = [], [], []
    qmanifest = json.loads((BASE / "task_query_manifest.json").read_text())
    q_by_task = {int(x["task_id"]): x for x in qmanifest.get("tasks", [])}
    query_audit = []
    for task in qmanifest.get("tasks", []):
        phrases = [q.get("phrase", "") for q in task.get("queries", [])]
        instruction = task.get("instruction", "")
        possible_missing = []
        if int(task["task_id"]) == 4:
            for phrase in ("wooden cabinet", "drawer"):
                if phrase in instruction.lower() and phrase not in [p.lower() for p in phrases]: possible_missing.append(phrase)
        if int(task["task_id"]) == 5 and "ramekin" in instruction.lower() and "ramekin" not in [p.lower() for p in phrases]:
            possible_missing.append("ramekin")
        query_audit.append({"task_id":task["task_id"],"task_name":task["task_name"],
            "instruction":instruction,"queries":task.get("queries",[]),"instruction_mentions_unqueried_terms":possible_missing,
            "interpretation":"lexical query-manifest omission only; it does not establish semantic-mask failure or actual K/V exposure"})

    for tau, episode_root in THRESHOLD_DIRS.items():
        for tid, sid in SCENARIOS:
            src = episode_root / "episodes" / f"task{tid}_state{sid}.json"
            cap_root = OUT / "reconstructed" / f"tau_{tau.replace('.', 'p')}" / f"task{tid}_state{sid}"
            mp = cap_root / "manifest.json"
            if not src.exists() or not mp.exists(): continue
            episode = json.loads(src.read_text()); recon = json.loads(mp.read_text())
            if recon.get("status") != "complete": continue
            if sha256(src) != recon.get("source_sha256"): raise RuntimeError(f"Source episode changed after reconstruction: {src}")
            if len(episode["records"]) != len(recon["records"]): raise RuntimeError(f"Record alignment mismatch {src}")
            initial_rgb_match=initial_state_match=None
            reference_npz=BASE/"diagnostic_records/e3_global_r5"/f"task{tid}_state{sid}"/"0000.npz"
            if reference_npz.exists() and recon["records"]:
                with np.load(reference_npz,allow_pickle=False) as old, np.load(recon["records"][0]["path"],allow_pickle=False) as new:
                    initial_rgb_match=bool(np.array_equal(old["raw_observation_rgb"],new["raw_rgb"]))
                    initial_state_match=bool(np.array_equal(old["pre_action_sim_state"],new["pre_action_state"]))
            role_sum={k:0.0 for k in role_names}; role_exp={k:0.0 for k in role_names}
            role_frame_rec={k:[] for k in role_names}; role_frame_vis={k:0 for k in role_names}
            age_counts={}; frame_flip=[]; last_fg=None
            for step,(rec, meta) in enumerate(zip(episode["records"],recon["records"])):
                if int(rec["step"])!=step or int(meta["step"])!=step: raise RuntimeError("nonsequential decision/observation join")
                with np.load(meta["path"],allow_pickle=False) as z:
                    role_occ=np.asarray(z["role_occupancy"],np.float32)
                if role_occ.shape!=(7,256): raise RuntimeError(f"unexpected role target shape {role_occ.shape}")
                reused=np.zeros(256,bool); reused[np.asarray(rec.get("reused_indices",[]),dtype=np.int64)]=True
                fresh=np.zeros(256,bool); fresh[np.asarray(rec.get("fresh_indices",[]),dtype=np.int64)]=True
                if np.any(reused&fresh) or int(reused.sum())!=int(rec.get("actual_reused_tokens",reused.sum())):
                    raise RuntimeError(f"partition mismatch at {tau}/{tid}/{sid}/{step}")
                source_steps=np.asarray(rec.get("source_steps",[]),dtype=np.int32)
                if source_steps.shape!=(256,): raise RuntimeError("source-step vector was not 256 positions")
                age=step-source_steps
                if np.any(age[reused]<0): raise RuntimeError("future source step detected")
                for a in age[reused]: age_counts[int(a)]=age_counts.get(int(a),0)+1
                fg_count=int(rec.get("semantic_fg_count",-1))
                # Semantic union masks are absent from BG-streak records. Counts alone
                # cannot reconstruct token identities, so no semantic transition is inferred.
                for ri, role in enumerate(role_names):
                    y=np.clip(role_occ[ri],0,1)
                    mass=float(y.sum()); exposed=float(y[reused].sum())
                    role_sum[role]+=mass; role_exp[role]+=exposed
                    if mass>0:
                        role_frame_vis[role]+=1
                        role_frame_rec[role].append(1-exposed/mass)
                    rec_rows.append({"threshold":tau,"task_id":tid,"state_id":sid,"step":step,
                        "episode_success":episode.get("success"),"role":role,"role_mass_patch_equiv":mass,
                        "role_mass_in_actual_reuse":exposed,"role_reuse_exposure":exposed/mass if mass>0 else "",
                        "semantic_fg_count_only":fg_count,"reused_patch_count":int(reused.sum()),
                        "source_age_mean_reused":float(age[reused].mean()) if reused.any() else "",
                        "source_age_p95_reused":float(np.percentile(age[reused],95)) if reused.any() else "",
                        "rgb_sha256":meta["rgb_sha256"],"sim_state_sha256":meta["sim_state_sha256"]})
                if last_fg is not None:
                    # Intentionally unavailable for streak JSON (only FG count logged).
                    pass
                last_fg=fg_count
                transition_rows.append({"threshold":tau,"task_id":tid,"state_id":sid,"step":step,
                    "semantic_fg_count":fg_count,"semantic_mask_tokens_saved":False,
                    "reuse_mask_count":int(reused.sum()),"source_age_max_reused":int(age[reused].max()) if reused.any() else 0,
                    "source_age_mean_reused":float(age[reused].mean()) if reused.any() else 0.0,
                    "bg_streak_due_count":len(rec.get("bg_streak_due_indices",[])),
                    "attention_protected_count":rec.get("attention_protected_count"),
                    "rgb_sha256":meta["rgb_sha256"]})
            for role in role_names:
                summary_rows.append({"threshold":tau,"task_id":tid,"state_id":sid,
                    "success":episode.get("success"),"steps":len(episode["records"]),"role":role,
                    "visible_frames":role_frame_vis[role],"pooled_role_mass":role_sum[role],
                    "pooled_reuse_exposure":role_exp[role]/role_sum[role] if role_sum[role]>0 else "",
                    "mean_frame_reuse_exposure":float(np.mean([1-x for x in role_frame_rec[role]])) if role_frame_rec[role] else "",
                    "p90_frame_reuse_exposure":float(np.percentile([1-x for x in role_frame_rec[role]],90)) if role_frame_rec[role] else "",
                    "source_age_counts_reused":json.dumps(age_counts,sort_keys=True),
                    "initial_rgb_matches_prior_R5_capture":initial_rgb_match,
                    "initial_state_matches_prior_R5_capture":initial_state_match,
                    "full_BG_streak_RGB_hashes_in_original_record":False})

    def write_csv(name, rows):
        if not rows: return
        p=OUT/name; p.parent.mkdir(parents=True,exist_ok=True)
        fields=list(dict.fromkeys(k for row in rows for k in row))
        with p.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
    write_csv("effective_role_exposure.csv",rec_rows)
    write_csv("scenario_role_exposure_summary.csv",summary_rows)
    write_csv("transition_source_age_metrics.csv",transition_rows)
    atomic_json(OUT/"semantic_query_audit.json",{"status":"complete","tasks":query_audit,
        "source_manifest":str(BASE/"task_query_manifest.json"),
        "limitation":"BG-streak records preserve semantic foreground counts but not token indices, per-query score maps, or role-specific query predictions. The replayed oracle labels and actual reused token indices support realized role exposure, but own-query recall, semantic union misses, and semantic-mask transition rates need frozen-model re-inference."})
    return {"status":"complete","role_frame_rows":len(rec_rows),"scenario_role_rows":len(summary_rows),
        "threshold_scenarios":len({(r["threshold"],r["task_id"],r["state_id"]) for r in summary_rows}),
        "query_audit":query_audit,"semantic_masks_recovered":False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("inventory", "reconstruct", "analyze", "all"))
    parser.add_argument("--smoke", action="store_true", help="Replay first 3 saved actions from task4/state0 into isolated smoke output")
    args = parser.parse_args()
    try:
        if args.stage in ("inventory", "all"):
            print(json.dumps(inventory(), indent=2)[:5000], flush=True)
        if args.stage in ("reconstruct", "all"):
            result = reconstruct(smoke=args.smoke)
            print(json.dumps(result, indent=2)[:5000], flush=True)
            if not args.smoke:
                atomic_json(OUT / "RUN_STATUS.json", {"stage":"recorded_action_reconstruction",
                    "status":result["status"],"completed_reconstructions":len(result.get("episodes",[])),
                    "updated_unix":time.time()})
        if args.stage in ("analyze", "all"):
            print(json.dumps(analyze_reconstruction(), indent=2)[:5000], flush=True)
    except BaseException as exc:
        if not args.smoke:
            atomic_json(OUT / "RUN_STATUS.json", {"stage":args.stage,"status":"failed",
                "error":repr(exc),"updated_unix":time.time()})
        raise


if __name__ == "__main__": main()
