#!/usr/bin/env python3
"""Level-1 live S1 benchmark: Fresh, reference, P4 O1/O2/O3, true in-place."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve()
ROOT = HERE.parents[4]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "experiments/kv_cache/outputs/level1_level2_execution_optimization/B_level1_true_inplace"
P2 = ROOT / "experiments/kv_cache/outputs/semantic_temporal_kv_optimization/P2_semantic_temporal_reuse"
REFERENCE_OUT = ROOT / "experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation"
TASKS, STATES, SEED, HORIZON, SETTLING = (4, 5, 7), (0, 1, 2), 7, 220, 10
E3_SHA = "7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4"
ARMS = {
    "B0_Fresh": {"fresh": True},
    "B1_S1_reference": {"fresh": False, "clone_prefill": True, "manager": "reference"},
    "B2_S1_P4_O1O2O3": {"fresh": False, "clone_prefill": True, "manager": "p4"},
    "B3_S1_true_inplace": {"fresh": False, "clone_prefill": False, "manager": "inplace"},
}
ACTIVE = {}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, sort_keys=True, default=str); f.write("\n"); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_csv(path, rows):
    rows = list(rows)
    if not rows: return
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader(); w.writerows(rows); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def install_runtime(core, detector_module, head, confidence_threshold, p4_pool_cls,
                    inplace_store_cls, fast_policy_call, shallow_cache_fn, *, smoke=False):
    """Install S1 instrumentation on the existing E3 BG-streak runner."""
    from experiments.kv_cache.experiments.stage3c_oracle_task_relevance import RefreshAttentionSidecar
    OriginalTap = core.E3Block24Tap
    OriginalManager = core.AdaptiveRollingKVSkip
    OriginalChoose = core.choose_mask
    OriginalPolicy = core._policy_call
    OriginalClone = core.clone_prefill_cache
    OriginalSave = core._save_decision_artifact
    OriginalThreshold = core.THRESHOLD
    OriginalFraction = core.ATTENTION_FRACTION
    OriginalTaskRel = core.TASK_RELEVANCE_ENABLED

    core.THRESHOLD = 0.475
    core.ATTENTION_FRACTION = 0.20
    core.TASK_RELEVANCE_ENABLED = True

    class DetectorTap(OriginalTap):
        def __init__(self, dino, callback=None):
            self.detector = None
            self.detector_elapsed_ms = 0.0
            def process(features):
                start = time.perf_counter()
                with torch.inference_mode():
                    logits = head(features.float())
                    xy, confidence = head.decode(logits)
                torch.cuda.synchronize(features.device)
                xy = xy[0].detach().cpu().numpy().astype(np.float32)
                conf = float(confidence[0].detach().cpu())
                valid = bool(np.isfinite(xy).all() and np.isfinite(conf) and conf >= confidence_threshold)
                mask = (detector_module.gripper_protection_mask(float(xy[0]), float(xy[1]))
                        if valid else np.zeros(256, dtype=bool))
                self.detector_elapsed_ms = (time.perf_counter() - start) * 1000.0
                self.detector = {"valid": valid, "xy": xy.tolist(), "confidence": conf,
                                 "mask": mask, "fallback": not valid,
                                 "inference_ms": self.detector_elapsed_ms}
                ACTIVE["latest_detection"] = self.detector
                if callback is not None: callback(features)
            super().__init__(dino, process)

    def choose(features, projected, attention, prior_streak):
        t0 = time.perf_counter()
        scores = core.current_e3_probabilities(features, projected)
        detection = ACTIVE.get("latest_detection") or {"valid": False, "mask": np.zeros(256, bool),
                                                        "fallback": True, "confidence": None, "xy": None}
        ranking_ms = 0.0
        def rank(rel, mandatory, fraction):
            nonlocal ranking_ms
            start = time.perf_counter()
            result = core.base.protect_top_background(rel, mandatory, fraction)
            ranking_ms += (time.perf_counter() - start) * 1000.0
            return result
        selection = detector_module.select_tokens(
            scores, 0.475, prior_streak, attention, 0.20,
            detection["mask"] if detection["valid"] else np.zeros(256, bool),
            detection_valid=bool(detection["valid"]), streak_limit=5, top_background_fn=rank)
        choice = {
            "foreground": selection.semantic_fg,
            "background": ~selection.mandatory_fg,
            "gripper_protected": selection.gripper,
            "mandatory_foreground": selection.mandatory_fg,
            "attention_protected": selection.attention,
            "bg_streak_before": np.asarray(prior_streak, np.int16).copy(),
            "bg_streak_current": selection.streak_now,
            "bg_streak_refresh": selection.streak_due,
            "fresh": selection.fresh, "reused": selection.reused,
            "bg_streak_after": selection.streak_after,
            "detector_fallback": selection.fallback,
            "counts": {
                "foreground": int(selection.semantic_fg.sum()),
                "attention_protected": int(selection.attention.sum()),
                "bg_streak_refresh": int(selection.streak_due.sum()),
                "streak_attention_overlap": int((selection.streak_due & selection.attention).sum()),
                "streak_foreground_overlap": int((selection.streak_due & selection.semantic_fg).sum()),
                "fresh_union": int(selection.fresh.sum()), "reused": int(selection.reused.sum()),
                "gripper_protected": int(selection.gripper.sum()),
                "gripper_additional": int((selection.gripper & ~selection.semantic_fg).sum()),
                "detector_fallback": int(selection.fallback),
            },
        }
        ACTIVE["latest_selection"] = {"mask_counts": dict(choice["counts"]),
            "selection_ms": (time.perf_counter() - t0) * 1000.0,
            "attention_ranking_ms": ranking_ms}
        if attention is not None:
            ACTIVE["latest_attention"] = np.asarray(attention, dtype=np.float32).copy()
        return scores, choice

    class RuntimeManager(OriginalManager):
        """Existing S1 adapter with the selected Level-1 storage implementation."""
        def __init__(self, model, rolling, layout, *args, **kwargs):
            options = ACTIVE["arm_config"]
            self._validation_source_snapshot = None
            if options["manager"] == "p4":
                if ACTIVE.get("buffer_pool") is None:
                    ACTIVE["buffer_pool"] = p4_pool_cls()
                super().__init__(model, rolling, layout, *args, optimized_indices=True,
                    strict_row_checks=False, fast_merge=True,
                    buffer_pool=ACTIVE["buffer_pool"], **kwargs)
            elif options["manager"] == "inplace":
                store = ACTIVE["inplace_store"]
                if not store.valid:
                    store.initialize_from_full_refresh(rolling)
                if store.cache is not rolling:
                    raise RuntimeError("True in-place arm lost persistent DynamicCache ownership")
                if smoke:
                    # Copy only in bounded validation; this is excluded from
                    # production timing and proves retained rows were untouched.
                    self._validation_source_snapshot = [
                        (k.detach().clone(), v.detach().clone())
                        for k, v in zip(rolling.key_cache, rolling.value_cache)
                    ]
                super().__init__(model, rolling, layout, *args, optimized_indices=True,
                    strict_row_checks=True, fast_merge=True,
                    inplace_storage=store, **kwargs)
            else:
                super().__init__(model, rolling, layout, *args, **kwargs)

        def validate(self, cache):
            if smoke:
                super().validate(cache)
                if self._validation_source_snapshot is not None:
                    reused = torch.as_tensor(np.flatnonzero(~self.mask) + 1,
                        dtype=torch.long, device=cache.key_cache[0].device)
                    for li, ((key, value), (old_key, old_value)) in enumerate(
                            zip(zip(cache.key_cache, cache.value_cache), self._validation_source_snapshot)):
                        if not torch.equal(key.index_select(2, reused), old_key.index_select(2, reused)):
                            raise AssertionError(f"In-place smoke overwrote retained K rows at layer {li}")
                        if not torch.equal(value.index_select(2, reused), old_value.index_select(2, reused)):
                            raise AssertionError(f"In-place smoke overwrote retained V rows at layer {li}")
                        if key.data_ptr() != self.source.key_cache[li].data_ptr() or \
                                value.data_ptr() != self.source.value_cache[li].data_ptr():
                            raise AssertionError(f"In-place output lost persistent ownership at layer {li}")
                return
            if ACTIVE["arm_config"]["manager"] == "reference":
                return super().validate(cache)
            # O3 production checks avoid full tensor equality and device syncs.
            if sorted(self.diag.get("layers", [])) != list(range(32)) or self.diag.get("unexpected"):
                raise AssertionError("Selective forward did not visit all 32 decoder layers")
            rows = self.diag.get("rows_by_layer", [])
            if len(rows) != 32:
                raise AssertionError("Missing per-layer projection accounting")
            ls, le = self.layout["language"]
            expected = 1 + int(self.mask.sum()) + (le - ls + 1)
            if any(r["q_projected_rows"] != self.length or
                   r["k_projected_rows"] != expected or r["v_projected_rows"] != expected for r in rows):
                raise AssertionError("Projection rows differ from the selected visual refresh mask")
            if self.capture_attention and (self.scores is None or tuple(self.scores.shape) != (256,)):
                raise AssertionError("Missing assembled layer-15 task-relevance scores")
            if len(cache.key_cache) != 32 or any(k.shape[-2] != self.length or v.shape[-2] != self.length
                                                   for k, v in zip(cache.key_cache, cache.value_cache)):
                raise AssertionError("Prefill cache layout changed")
            if self.inplace_storage is not None:
                self.inplace_storage.require_valid()

    def manager_factory(model, rolling, layout, *args, **kwargs):
        return RuntimeManager(model, rolling, layout, *args, **kwargs)

    def policy_call(model, processor, image, prompt, device, key, intervention=None, monitor=True):
        arm_cfg = ACTIVE["arm_config"]
        selective_inplace = bool(arm_cfg and arm_cfg["manager"] == "inplace" and
                                 getattr(intervention, "inplace_storage", None) is not None)
        pred, elapsed, row_monitor = fast_policy_call(
            model, processor, image, prompt, device, key, intervention,
            clone_prefill=bool(arm_cfg and arm_cfg.get("clone_prefill", False)),
            monitor=bool(smoke and monitor))
        if (arm_cfg and arm_cfg["manager"] == "inplace" and
                getattr(intervention, "inplace_storage", None) is None and
                not ACTIVE["inplace_store"].valid):
            ACTIVE["inplace_store"].initialize_from_full_refresh(pred["cache"])
        manager = intervention if hasattr(intervention, "diag") else None
        diag = manager.diag if manager is not None else None
        ACTIVE.setdefault("call_extras", []).append({
            "cache_capture": pred.get("cache_capture"),
            "cache_snapshot_bytes": int(pred.get("cache_snapshot_bytes", 0)),
            "kv_full_copy_bytes_estimate": (sum(k.numel()*k.element_size()+v.numel()*v.element_size()
                for k,v in zip(manager.source.key_cache, manager.source.value_cache)) if manager is not None and arm_cfg and arm_cfg["manager"] in ("reference", "p4") else 0),
            "attention_capture_ms": float(getattr(intervention, "capture_ms", 0.0) or 0.0),
            "projection_layers_observed": len(diag.get("rows_by_layer", [])) if diag else 32,
            "inplace_transaction_summary": dict(ACTIVE["inplace_store"].last_summary) if selective_inplace else None,
            "detector_valid": bool((ACTIVE.get("latest_detection") or {}).get("valid", False)),
            "detector_fallback": bool((ACTIVE.get("latest_detection") or {}).get("fallback", False)),
            "selection_mask_counts": dict((ACTIVE.get("latest_selection") or {}).get("mask_counts", {})),
            "selection_ms": float((ACTIVE.get("latest_selection") or {}).get("selection_ms", 0.0)),
            "attention_ranking_ms": float((ACTIVE.get("latest_selection") or {}).get("attention_ranking_ms", 0.0)),
            "active_rows_by_layer": [{k:v for k,v in row.items() if k != "active_original_positions"}
                                      for row in diag.get("active_rows_by_layer", [])] if diag else [],
            "projection_rows_by_layer": list(diag.get("rows_by_layer", [])) if diag else [],
            "hidden_state_boundary_records": [{k:v for k,v in vars(x).items() if k != "removed_positions"}
                for x in getattr(getattr(intervention, "schedule", None), "records", [])],
        })
        return pred, elapsed, row_monitor

    def clone_for_arm(cache):
        start = time.perf_counter()
        # fast_policy_call_with_ids returns an independently owned deep prefill
        # snapshot for B1/B2 and a shallow tensor-reference cache for B3. A
        # second clone here was redundant and outside policy timing.
        result = cache
        ACTIVE.setdefault("outside_cache_clone_ms", []).append((time.perf_counter()-start)*1000.0)
        return result

    core.E3Block24Tap = DetectorTap
    core.choose_mask = choose
    core.AdaptiveRollingKVSkip = manager_factory
    core._policy_call = policy_call
    core.clone_prefill_cache = clone_for_arm
    return {"originals": (OriginalTap, OriginalManager, OriginalChoose, OriginalPolicy, OriginalClone,
                           OriginalSave, OriginalThreshold, OriginalFraction, OriginalTaskRel),
            "restore": lambda: restore_core(core, OriginalTap, OriginalManager, OriginalChoose,
                OriginalPolicy, OriginalClone, OriginalSave, OriginalThreshold, OriginalFraction, OriginalTaskRel)}


def restore_core(core, tap, manager, choose, policy, clone, save, threshold, fraction, enabled):
    core.E3Block24Tap=tap; core.AdaptiveRollingKVSkip=manager; core.choose_mask=choose
    core._policy_call=policy; core.clone_prefill_cache=clone; core._save_decision_artifact=save
    core.THRESHOLD=threshold; core.ATTENTION_FRACTION=fraction; core.TASK_RELEVANCE_ENABLED=enabled


def load_models(core, head_cls):
    from experiments.kv_cache.experiments.e3_global_hybrid_r5.gripper_relevance_ablation import (
        GripperKeypointHead, select_tokens, gripper_protection_mask,
    )
    model, processor, dino, runtime = core.base.load_components()
    if sha(core.base.E3_PATH) != E3_SHA: raise RuntimeError("E3 epoch-26 checkpoint SHA mismatch")
    manifest_path = REFERENCE_OUT / "detector_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    detector_path = Path(manifest["checkpoint_path"])
    if not detector_path.is_file() or sha(detector_path) != manifest["sha256"]:
        raise RuntimeError("Frozen original block24 gripper-detector checkpoint SHA mismatch")
    alignment = json.loads((REFERENCE_OUT / "spatial_alignment_validation.json").read_text())
    if alignment.get("status") != "passed": raise RuntimeError("S1 policy RGB/oracle alignment gate failed")
    head = GripperKeypointHead().eval().to("cuda:0")
    saved = torch.load(detector_path, map_location="cuda:0", weights_only=False)
    head.load_state_dict(saved["state_dict"], strict=True)
    for p in head.parameters(): p.requires_grad_(False)
    runtime["unnorm_key"] = core.base.resolve_unnorm_key(model, "libero_spatial")
    return model, processor, dino, runtime, head, float(manifest["confidence_threshold"]), manifest, alignment


def fixed_mask_preflight(core, detector_module):
    rng = np.random.default_rng(921)
    scores = rng.random((5, 256), dtype=np.float32)
    attention = rng.random(256, dtype=np.float32)
    streak = rng.integers(0, 5, size=256, dtype=np.int16)
    grip = detector_module.gripper_protection_mask(112, 112)
    old_prob = core.current_e3_probabilities
    old_threshold, old_fraction, old_enabled = core.THRESHOLD, core.ATTENTION_FRACTION, core.TASK_RELEVANCE_ENABLED
    core.current_e3_probabilities = lambda *_: scores
    core.THRESHOLD, core.ATTENTION_FRACTION, core.TASK_RELEVANCE_ENABLED = 0.475, 0.20, True
    try:
        _, old = core.choose_mask(None, None, attention, streak)
    finally:
        core.current_e3_probabilities = old_prob
        core.THRESHOLD, core.ATTENTION_FRACTION, core.TASK_RELEVANCE_ENABLED = old_threshold, old_fraction, old_enabled
    no_grip = detector_module.select_tokens(scores, 0.475, streak, attention, 0.20, np.zeros(256, bool),
        detection_valid=True, streak_limit=5,
        top_background_fn=lambda rel, mandatory, frac: core.base.protect_top_background(rel, mandatory, frac))
    new = detector_module.select_tokens(scores, 0.475, streak, attention, 0.20, grip,
        detection_valid=True, streak_limit=5,
        top_background_fn=lambda rel, mandatory, frac: core.base.protect_top_background(rel, mandatory, frac))
    checks = {
        "threshold": 0.475,
        "gripper_center_3x3_tokens": int(grip.sum()),
        "attention_fraction_of_eligible_bg": 0.20,
        "attention_only_on_nonmandatory_bg": not bool((new.attention & new.mandatory_fg).any()),
        "no_reuse_inside_gripper": not bool((new.reused & grip).any()),
        "partition_256": int(new.fresh.sum() + new.reused.sum()) == 256,
        "baseline_no_gripper_matches_existing_selector": bool(
            np.array_equal(no_grip.fresh, old["fresh"]) and
            np.array_equal(no_grip.reused, old["reused"]) and
            np.array_equal(no_grip.streak_now, old["bg_streak_current"]) and
            np.array_equal(no_grip.streak_after, old["bg_streak_after"]) and
            np.array_equal(no_grip.attention, old["attention_protected"])),
        "historical_selector_foreground_count": int(old["foreground"].sum()),
    }
    if not all(checks[k] for k in ("attention_only_on_nonmandatory_bg", "no_reuse_inside_gripper",
                                   "partition_256", "baseline_no_gripper_matches_existing_selector")):
        raise RuntimeError(f"Selector preflight failed: {checks}")
    return checks


def run_fresh_episode(core, model, processor, device, key, default_action, task_id, state_id,
                      fast_policy_call, *, smoke_steps=None):
    from experiments.kv_cache.experiments.closed_loop_language_kv_reuse import policy_image_from_observation
    seed = SEED
    from experiments.kv_cache.experiments.closed_loop_language_kv_reuse import seed_everything
    seed_everything(seed)
    task, states, env = core.make_env_and_task(task_id)
    prompt = f"In: What action should the robot take to {task.language.lower()}?\nOut:"
    rows=[]; done=False; t_episode=time.perf_counter()
    try:
        env.reset(); obs=env.set_init_state(states[state_id])
        for _ in range(SETTLING): obs,_,done,_=env.step(default_action)
        horizon = int(smoke_steps or HORIZON)
        for step in range(horizon):
            image = policy_image_from_observation(obs, True)
            pred, latency, monitor = fast_policy_call(model, processor, image, prompt, torch.device("cuda:0"), key,
                                                        None, clone_prefill=False, monitor=False)
            monitor.validate(prefill_length=pred["prefill_length"], projected_kv_rows=pred["prefill_length"])
            action = core._action_for_env(pred)
            rows.append({"step":step,"success_after_action":False,"policy_latency_ms":float(latency),
                "actual_reused_tokens":0,"actual_reuse_coverage":0.0,"k_projection_rows_skipped":0,
                "v_projection_rows_skipped":0,"semantic_fg_count":None,"attention_protected_count":0,
                "refresh_type":"fresh","peak_gpu_memory_bytes":int(torch.cuda.max_memory_allocated(torch.device("cuda:0"))),
                "action_token_ids":pred["action_token_ids"],"policy_action":np.asarray(pred["policy_action"]).tolist()})
            obs,_,done,_=env.step(action.tolist()); rows[-1]["success_after_action"]=bool(done)
            if done: break
        return {"status":"complete","arm":"B0_Fresh","task_id":task_id,"state_id":state_id,
                "success":bool(done),"steps":len(rows),"records":rows,
                "episode_wall_ms":(time.perf_counter()-t_episode)*1000.0,
                "policy_inference_total_ms":sum(r["policy_latency_ms"] for r in rows)}
    finally: env.close()


def run():
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument("--phase",choices=("smoke","run"),default="smoke")
    ap.add_argument("--resume",action="store_true"); a=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    from experiments.kv_cache.experiments.e3_global_hybrid_r5 import e3_bg_streak5 as core
    from experiments.kv_cache.experiments.adaptive_hybrid_kv_runner import AdaptiveRollingKVSkip
    from experiments.kv_cache.experiments.e3_global_hybrid_r5.gripper_relevance_ablation import (
        GripperKeypointHead, select_tokens, gripper_protection_mask,
    )
    from experiments.kv_cache.experiments.e3_global_hybrid_r5.p4_execution_optimization import PersistentRollingBufferPool
    from experiments.kv_cache.experiments.level1_level2_execution_optimization.inplace_kv_cache import InPlaceRollingKVCache
    from experiments.kv_cache.experiments.level1_level2_execution_optimization.fast_inference import fast_policy_call_with_ids, shallow_prefill_cache
    from experiments.kv_cache.experiments.closed_loop_language_kv_reuse import seed_everything
    from experiments.kv_analysis.experiments.extract_libero_image import DEFAULT_STEP_ACTION
    detector_module=type("DetectorOps",(),{"select_tokens":select_tokens,"gripper_protection_mask":gripper_protection_mask})
    model,processor,dino,runtime,head,detector_conf,detector_manifest,alignment=load_models(core,GripperKeypointHead)
    device=torch.device("cuda:0"); action_unnorm_key=runtime["unnorm_key"]
    if action_unnorm_key not in model.norm_stats:
        raise RuntimeError(
            f"Resolved action normalization key {action_unnorm_key!r} is absent from model.norm_stats: "
            f"{sorted(model.norm_stats)}"
        )
    mask_validation=fixed_mask_preflight(core,detector_module)
    source_hashes={"runner":sha(HERE),"core":sha(Path(core.__file__)),
        "adaptive_runner":sha(ROOT/"experiments/kv_cache/experiments/adaptive_hybrid_kv_runner.py"),
        "fast_inference":sha(ROOT/"experiments/kv_cache/experiments/level1_level2_execution_optimization/fast_inference.py"),
        "inplace_helper":sha(ROOT/"experiments/kv_cache/experiments/level1_level2_execution_optimization/inplace_kv_cache.py")}
    cfg={"experiment":"Level 1 cache execution comparison","source_commit":subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,text=True,capture_output=True).stdout.strip(),
        "model_checkpoint_sha256":E3_SHA,"detector_sha256":detector_manifest["sha256"],"detector_threshold":detector_conf,
        "openvla_revision":runtime["meta"].get("resolved_revision"),"transformers":runtime["meta"].get("transformers_version"),
        "torch":torch.__version__,"cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(0),
        "s1":{"semantic":"original E3 epoch26 RAW sigmoid cosine","threshold":0.475,"detector":"original E3 block24; 3x3","task_relevance_fraction":0.20,
              "attention_layer":15,"attention_source":"previous-decision assembled Q/K","BG_streak":5,"temporal_gate":False,"precision":"BF16 policy runtime"},
        "scenarios":[{"task_id":t,"state_id":s} for t in TASKS for s in STATES],"seed":SEED,"settling_steps":SETTLING,"horizon":HORIZON,
        "arms":ARMS,"source_hashes":source_hashes,"selection_preflight":mask_validation,
        "cache_semantics":{"B1":"copy-on-write reference merge; one owned prefill snapshot during generation capture","B2":"O1 ping-pong buffers + O2 cached indices + O3 production checks; one owned prefill snapshot during generation capture","B3":"direct index_copy_ into persistent source K/V; shallow prefill references; no successful-step full-cache clone/copy"}}
    fingerprint=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest();cfg["run_fingerprint"]=fingerprint
    previous_cfg_path = OUT/"experiment_configuration.json"
    previous_cfg = json.loads(previous_cfg_path.read_text()) if previous_cfg_path.is_file() else None
    compatible_previous_fingerprint = None
    if previous_cfg and previous_cfg.get("run_fingerprint"):
        old_cmp, new_cmp = dict(previous_cfg), dict(cfg)
        old_cmp.pop("run_fingerprint", None); new_cmp.pop("run_fingerprint", None)
        old_hashes = dict(old_cmp.get("source_hashes", {})); new_hashes = dict(new_cmp.get("source_hashes", {}))
        # Do not shadow the `key` variable holding the action normalization
        # dataset below.  A prior version reused `key` here and passed the
        # literal string "fast_inference" to predict_action on Fresh episodes.
        for source_name in ("runner", "fast_inference"):
            old_hashes.pop(source_name, None); new_hashes.pop(source_name, None)
        old_cmp["source_hashes"], new_cmp["source_hashes"] = old_hashes, new_hashes
        # Only the runner bug-fix and the hidden-state-specific monitor branch
        # in fast_inference are tolerated for B-artifact recovery. B uses the
        # unchanged single-generation and cache-capture code paths. Every model,
        # selector, runtime, scenario, and storage-helper identity stays exact.
        if old_cmp == new_cmp:
            compatible_previous_fingerprint = previous_cfg["run_fingerprint"]
    legacy_resume_path = OUT / "legacy_resume_artifacts.json"
    legacy_resume = json.loads(legacy_resume_path.read_text()) if legacy_resume_path.is_file() else {"artifacts": {}}
    atomic_json(OUT/"experiment_configuration.json",cfg)
    atomic_json(OUT/"preflight_validation.json",{"status":"selector_static_passed","mask_checks":mask_validation,
        "model_sha256":E3_SHA,"detector_sha256":detector_manifest["sha256"],"alignment_status":alignment.get("status"),"source_hashes":source_hashes})
    if a.phase=="smoke":
        # One real six-decision S1 episode on the true in-place path. Dedicated
        # projection hooks and cache snapshots are enabled only in this smoke.
        ACTIVE.clear(); ACTIVE.update({"arm":"B3_S1_true_inplace","arm_config":ARMS["B3_S1_true_inplace"],
            "inplace_store":InPlaceRollingKVCache(32),"buffer_pool":None,"call_extras":[],"outside_cache_clone_ms":[]})
        patch=install_runtime(core,detector_module,head,detector_conf,PersistentRollingBufferPool,InPlaceRollingKVCache,
                              fast_policy_call_with_ids,shallow_prefill_cache,smoke=True)
        try:
            # The existing loader leaves native OpenVLA block-24 weights active;
            # the established episode runner swaps in E3 only for its sidecar.
            episode=core.run_episode(4,0,model,processor,dino,runtime,smoke_steps=6)
            records=episode["records"]
            if len(records)<6 or records[0]["refresh_reason"]!="initial_full_refresh":
                raise RuntimeError("In-place live smoke did not complete the initial refresh plus five decisions")
            if not ACTIVE["inplace_store"].valid or ACTIVE["inplace_store"].transaction_count<5:
                raise RuntimeError("In-place cache did not remain valid through repeated selective decisions")
            if any(int(r["k_projection_rows_skipped"]) != int(r["v_projection_rows_skipped"]) for r in records):
                raise RuntimeError("Smoke K/V skip counts differ")
            result={"status":"passed","steps":len(records),"success":episode["success"],
                "refresh_reasons":[r["refresh_reason"] for r in records],
                "reuse_counts":[r["actual_reused_tokens"] for r in records],
                "k_projection_rows_skipped":[r["k_projection_rows_skipped"] for r in records],
                "v_projection_rows_skipped":[r["v_projection_rows_skipped"] for r in records],
                "max_token_age":[r["token_age_max"] for r in records],
                "inplace_transactions":ACTIVE["inplace_store"].transaction_count,
                "storage_signature_preserved":ACTIVE["inplace_store"].valid,
                "detector_valid_count":sum(bool(x.get("detector_valid")) for x in ACTIVE["call_extras"]),
                "detector_fallback_count":sum(bool(x.get("detector_fallback")) for x in ACTIVE["call_extras"]),
                "selection_mask_counts":[x.get("selection_mask_counts",{}) for x in ACTIVE["call_extras"]],
                "mask_alignment":mask_validation,"runtime_capture":"single generate; shallow prefill tensor references; action IDs decoded from same generation",
                "recorded_cache_extras":ACTIVE["call_extras"]}
            atomic_json(OUT/"live_smoke_validation.json",result)
            atomic_json(OUT/"RUN_STATUS.json",{"status":"smoke_passed","phase":"B_level1_true_inplace","stage":"six_decision_live_cycle",
                "run_fingerprint":fingerprint,"resume_command":f"python {HERE} --phase run --resume","updated_unix":time.time()})
            print(json.dumps(result,indent=2))
        finally: patch["restore"]()
        return

    # Full persistent run is launched only after smoke and structural gates pass.
    smoke_status=json.loads((OUT/"live_smoke_validation.json").read_text())
    if smoke_status.get("status")!="passed" or smoke_status.get("inplace_transactions", 0) < 5:
        raise RuntimeError("Live in-place smoke gate has not passed")
    original_block={k:v.detach().clone() for k,v in dino.blocks[23].state_dict().items()}
    original_clone=core.clone_prefill_cache
    patch=install_runtime(core,detector_module,head,detector_conf,PersistentRollingBufferPool,InPlaceRollingKVCache,
                          fast_policy_call_with_ids,shallow_prefill_cache,smoke=False)
    results=[]; scenario_order=[(t,s) for t in TASKS for s in STATES]
    rng=random.Random(123)
    arms_order=list(ARMS)
    try:
        for scenario_index,(task_id,state_id) in enumerate(scenario_order):
            order=arms_order.copy();rng.shuffle(order)
            for arm in order:
                arm_cfg=ARMS[arm]
                fp=hashlib.sha256((fingerprint+arm+json.dumps(arm_cfg,sort_keys=True)).encode()).hexdigest()
                ep_path=OUT/"episodes"/arm/f"task{task_id}_state{state_id}.json"
                if a.resume and ep_path.is_file():
                    prior=json.loads(ep_path.read_text())
                    prior_fp = prior.get("run_fingerprint")
                    compatible_prior_fp = (hashlib.sha256((compatible_previous_fingerprint+arm+
                        json.dumps(arm_cfg,sort_keys=True)).encode()).hexdigest()
                        if compatible_previous_fingerprint else None)
                    rel_episode = str(ep_path.relative_to(OUT))
                    legacy_entry = legacy_resume.get("artifacts", {}).get(rel_episode, {})
                    legacy_valid = bool(legacy_entry) and sha(ep_path) == legacy_entry.get("sha256")
                    if prior.get("status")=="complete" and (prior_fp in (fp, compatible_prior_fp) or legacy_valid):
                        results.append(prior);continue
                manager_kind = arm_cfg.get("manager", "fresh")
                ACTIVE.clear();ACTIVE.update({"arm":arm,"arm_config":arm_cfg,"inplace_store":InPlaceRollingKVCache(32) if manager_kind=="inplace" else None,
                    "buffer_pool":None,"call_extras":[],"outside_cache_clone_ms":[]})
                core.OUT=OUT/"episodes"/arm
                core.OUT.mkdir(parents=True,exist_ok=True)
                core.DIAGNOSTIC_DIR=core.OUT/"diagnostics"
                core.RUN_FINGERPRINT=fp;core.ARMS=(arm,);core.THRESHOLD=0.475;core.ATTENTION_FRACTION=0.20;core.TASK_RELEVANCE_ENABLED=True
                if arm_cfg["fresh"]:
                    dino.blocks[23].load_state_dict(original_block,strict=True)
                    episode=run_fresh_episode(core,model,processor,device,action_unnorm_key,DEFAULT_STEP_ACTION,task_id,state_id,
                                               fast_policy_call_with_ids)
                else:
                    dino.blocks[23].load_state_dict(runtime["e3_payload"]["block"],strict=True)
                    core.clone_prefill_cache = (lambda cache: cache) if manager_kind=="inplace" else original_clone
                    episode=core.run_episode(task_id,state_id,model,processor,dino,runtime)
                    extras=ACTIVE.get("call_extras",[])
                    for idx,record in enumerate(episode["records"]):
                        extra=extras[idx] if idx<len(extras) else {}
                        record.update({"cache_capture_copy_bytes":extra.get("cache_snapshot_bytes",0),
                            "kv_full_copy_bytes_estimate":extra.get("kv_full_copy_bytes_estimate",0),
                            "attention_capture_ms":extra.get("attention_capture_ms",record.get("attention_capture_ms",0)),
                            "rolling_cache_bookkeeping_ms":ACTIVE.get("outside_cache_clone_ms",[])[0] if idx==0 and ACTIVE.get("outside_cache_clone_ms") else 0.0,
                            "cache_storage_mode":"inplace" if manager_kind=="inplace" else "copy_on_write"})
                episode.update({"status":"complete","arm":arm,"task_id":task_id,"state_id":state_id,
                    "configuration":arm_cfg,"run_fingerprint":fp,"source_extras":ACTIVE.get("call_extras",[]),
                    "inplace_final_valid":bool(ACTIVE.get("inplace_store") and ACTIVE["inplace_store"].valid) if manager_kind=="inplace" else None})
                atomic_json(ep_path,episode);results.append(episode)
                scenario_rows=[]
                for r in results:
                    scenario_rows.append({"arm":r["arm"],"task_id":r["task_id"],"state_id":r["state_id"],
                        "success":r["success"],"steps":r["steps"],"run_fingerprint":r["run_fingerprint"],
                        "policy_inference_total_ms":sum(float(q.get("policy_latency_ms",0)) for q in r["records"]),
                        "mean_policy_latency_ms":float(np.mean([q.get("policy_latency_ms",0) for q in r["records"]])) if r["records"] else None,
                        "mean_reuse_coverage":float(np.mean([q.get("actual_reuse_coverage",0) for q in r["records"]])) if r["records"] else 0.0,
                        "mean_reuse_selective_only":float(np.mean([q.get("actual_reuse_coverage",0) for q in r["records"][1:]])) if len(r["records"])>1 else 0.0,
                        "k_rows_skipped":sum(int(q.get("k_projection_rows_skipped",0)) for q in r["records"]),
                        "v_rows_skipped":sum(int(q.get("v_projection_rows_skipped",0)) for q in r["records"]),
                        "cache_capture_copy_bytes":sum(int(q.get("cache_capture_copy_bytes",0)) for q in r["records"]),
                        "max_token_age":max([int(q.get("token_age_max",0)) for q in r["records"]] or [0])})
                atomic_csv(OUT/"closed_loop_results.csv",scenario_rows)
                atomic_json(OUT/"RUN_STATUS.json",{"status":"running","phase":"B_level1_true_inplace","stage":"closed_loop",
                    "active_scenario":{"task_id":task_id,"state_id":state_id,"arm":arm},
                    "completed_episodes":len(results),"target_episodes":36,"run_fingerprint":fingerprint,
                    "resume_command":f"python {HERE} --phase run --resume","updated_unix":time.time()})
        atomic_json(OUT/"RUN_STATUS.json",{"status":"complete","phase":"B_level1_true_inplace","stage":"closed_loop",
            "completed_episodes":len(results),"target_episodes":36,"run_fingerprint":fingerprint,"updated_unix":time.time()})
    except BaseException as exc:
        atomic_json(OUT/"RUN_STATUS.json",{"status":"failed_resumable","phase":"B_level1_true_inplace","error":repr(exc),
            "completed_episodes":len(results),"target_episodes":36,"run_fingerprint":fingerprint,
            "resume_command":f"python {HERE} --phase run --resume","updated_unix":time.time()})
        raise
    finally: patch["restore"]()


if __name__ == "__main__": run()
