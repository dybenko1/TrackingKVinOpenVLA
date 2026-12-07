#!/usr/bin/env python3
"""E3 Global rolling cache with a five-consecutive-background refresh rule.

This is an additive follow-up to the published E3 Global R5 comparison. The
original runner and its outputs remain untouched. It uses the same E3 model,
CLIP prompt ensemble, thresholds, 10% task-relevance budget and LIBERO cells.
"""
from __future__ import annotations

import csv, hashlib, json, os, sys, time, traceback
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as base

REPO = base.ROOT
OUT = REPO / "experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5"
ARMS = ("e3_global_bg_streak5",)
TASKS, STATES, HORIZON, SEED = (4, 5, 7), (0, 1, 2), 220, 7
BG_STREAK_LIMIT = 5
ATTENTION_FRACTION = base.ATTENTION_FRACTION
THRESHOLD = base.THRESHOLDS["e3_global_r5"]
TASK_RELEVANCE_ENABLED = True
DIAGNOSTIC_DIR = None
RUNNER_SHA = base.sha(Path(__file__))
BASE_FINGERPRINT = "fc18cd20705e9125ff86c305f836e7ff3d4ee348a64561b8cb359cd3529c5aed"

sys.path.insert(0, str(REPO / "experiments/kv_cache/experiments"))
from adaptive_hybrid_kv_runner import (
    AdaptiveRollingKVSkip, cache_identity_signature,
)
from experiments.kv_cache.experiments.stage3c_oracle_task_relevance import RefreshAttentionSidecar
from experiments.kv_cache.experiments.stage4a_oracle_free_attention import _action_for_env, _policy_call
from experiments.kv_cache.experiments.closed_loop_language_kv_reuse import policy_image_from_observation, seed_everything
from experiments.kv_cache.experiments.static_reuse_experiment import cache_layers, clone_prefill_cache
from experiments.kv_cache.experiments.stage3b_oracle_full_kv_matrix import make_env_and_task


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, sort_keys=True, default=str)
        f.write("\n"); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader(); w.writerows(rows); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def current_e3_probabilities(features, projected_text):
    # Keep the E3 experiment's original sigmoid(cosine) scoring and threshold.
    return base.raw_maps(features[0], projected_text, None).detach().cpu().numpy().astype(np.float32)


class E3Block24Tap:
    """Use the already-validated E3 final-DINO-block hook and normalization."""
    def __init__(self, dino, callback=None):
        self.dino=dino; self.callback=callback; self.features=None; self.calls=0; self.handle=None
    def __enter__(self):
        def hook(_module, _inputs, output):
            if isinstance(output,(tuple,list)): output=output[0]
            self.calls+=1
            self.features=self.dino.norm(output)[:,5:,:].detach()
            if self.callback is not None: self.callback(self.features)
        self.handle=self.dino.blocks[23].register_forward_hook(hook)
        return self
    def __exit__(self,*_):
        if self.handle is not None: self.handle.remove()


def pure_semantic_streak_mask(scores, threshold, bg_streak):
    """Exact BG-streak-5 semantic selection; no attention or role protector."""
    scores = np.asarray(scores, dtype=np.float32)
    prior = np.asarray(bg_streak, dtype=np.int16)
    if scores.ndim != 2 or scores.shape[1] != 256 or prior.shape != (256,):
        raise ValueError(f"Expected scores [queries,256] and streak [256], got {scores.shape}/{prior.shape}")
    if not np.isfinite(scores).all() or not 0.0 < float(threshold) < 1.0:
        raise ValueError("Nonfinite semantic scores or invalid probability threshold")
    fg = scores.max(axis=0) >= float(threshold)
    bg = ~fg
    streak_now = np.where(bg, prior + 1, 0).astype(np.int16)
    streak_due = streak_now >= BG_STREAK_LIMIT
    fresh = fg | streak_due
    streak_after = streak_now.copy()
    streak_after[fresh] = 0
    return fg, bg, streak_now, streak_due, fresh, ~fresh, streak_after


def choose_mask(features, projected_text, last_attention, bg_streak):
    scores = current_e3_probabilities(features, projected_text)
    fg, bg, streak_now, streak_due, semantic_fresh, semantic_reused, streak_after = pure_semantic_streak_mask(scores, THRESHOLD, bg_streak)
    # Same stable ranking and half-up top-10% rounding as the established R5 arm.
    if TASK_RELEVANCE_ENABLED:
        if last_attention is None:
            raise RuntimeError("Task-relevance is enabled but no previous attention map exists")
        protected, _ = base.protect_top_background(last_attention, fg, ATTENTION_FRACTION)
    else:
        protected = np.zeros(256, dtype=bool)
    fresh = fg | protected | streak_due
    reused = ~fresh
    # Re-arm the five-step rule only after this token was actually recomputed.
    streak_after = streak_now.copy()
    streak_after[fresh] = 0
    return scores, {
        "foreground": fg, "background": bg, "attention_protected": protected,
        "bg_streak_before": bg_streak.copy(), "bg_streak_current": streak_now,
        "bg_streak_refresh": streak_due, "fresh": fresh, "reused": reused,
        "bg_streak_after": streak_after,
        "counts": {"foreground": int(fg.sum()), "attention_protected": int(protected.sum()),
                   "bg_streak_refresh": int(streak_due.sum()),
                   "streak_attention_overlap": int((streak_due & protected).sum()),
                   "streak_foreground_overlap": int((streak_due & fg).sum()),
                   "fresh_union": int(fresh.sum()), "reused": int((~fresh).sum())}}


def _sim_state_payload(env):
    """Return stable simulator-state fields for exact pre-action provenance."""
    sim = getattr(env, "sim", None)
    if sim is None:
        raise RuntimeError("LIBERO environment exposes no simulator for pre-action state capture")
    state = sim.get_state()
    payload = {}
    for name in ("time", "qpos", "qvel", "act", "udd_state"):
        value = getattr(state, name, None)
        if value is None:
            continue
        if isinstance(value, np.ndarray) or hasattr(value, "__array__"):
            payload[name] = np.asarray(value).copy()
        elif isinstance(value, (str, int, float, bool)):
            payload[name] = value
        else:
            payload[name] = repr(value)
    if not any(k in payload for k in ("qpos", "qvel")):
        raise RuntimeError("Simulator state omitted qpos/qvel fields")
    return payload

def _state_sha256(payload):
    digest = hashlib.sha256()
    for key in sorted(payload):
        digest.update(key.encode())
        value = payload[key]
        if isinstance(value, np.ndarray):
            digest.update(str(value.dtype).encode()); digest.update(str(value.shape).encode()); digest.update(value.tobytes())
        else:
            digest.update(json.dumps(value, sort_keys=True, default=str).encode())
    return digest.hexdigest()

def _save_decision_artifact(directory, step, image, pre_state, scores, choice, action_tokens, policy_action, env_action):
    if directory is None: return None
    image_array = np.asarray(image.convert("RGB") if hasattr(image, "convert") else image, dtype=np.uint8)
    if image_array.ndim != 3 or image_array.shape[-1] != 3:
        raise RuntimeError(f"Expected policy RGB [H,W,3], got {image_array.shape}")
    image_bytes = image_array.tobytes(); image_sha = hashlib.sha256(image_bytes).hexdigest()
    state_sha = _state_sha256(pre_state)
    path = directory / f"decision_{step:04d}.npz"
    tmp = path.with_suffix(".npz.tmp")
    arrays = {"policy_input_rgb": image_array, "semantic_scores": np.asarray(scores, np.float32),
              "semantic_fg": np.asarray(choice["foreground"], bool), "semantic_bg": np.asarray(choice["background"], bool),
              "bg_streak_before": np.asarray(choice["bg_streak_before"], np.int16),
              "bg_streak_current": np.asarray(choice["bg_streak_current"], np.int16),
              "streak_refresh": np.asarray(choice["bg_streak_refresh"], bool),
              "fresh_mask": np.asarray(choice["fresh"], bool), "reuse_mask": np.asarray(choice["reused"], bool),
              "bg_streak_after": np.asarray(choice["bg_streak_after"], np.int16),
              "source_steps": np.asarray(choice.get("source_steps", np.full(256, -1)), np.int32),
              "token_age": np.asarray(choice.get("token_age", np.zeros(256)), np.int16),
              "action_token_ids": np.asarray(action_tokens, np.int64),
              "policy_action": np.asarray(policy_action, np.float32), "environment_action": np.asarray(env_action, np.float32)}
    for key, value in pre_state.items():
        if isinstance(value, np.ndarray): arrays[f"sim_{key}"] = value
        else: arrays[f"sim_{key}"] = np.asarray(str(value))
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    return {"path": str(path), "policy_rgb_sha256": image_sha, "pre_action_sim_state_sha256": state_sha,
            "artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def run_episode(task_id, state_id, model, processor, dino, runtime, *, smoke_steps=None):
    seed_everything(SEED)
    task, states, env = make_env_and_task(task_id)
    description = task.language
    prompt = f"In: What action should the robot take to {description.lower()}?\nOut:"
    cache_entry = base.cached_task_queries(description, runtime)
    specs = cache_entry["specs"]
    projected = cache_entry["projected"]["e3_global_r5"]
    dino.blocks[23].load_state_dict(runtime["e3_payload"]["block"], strict=True)
    records, rolling, layout = [], None, None
    last_attention = None
    bg_streak = np.zeros(256, dtype=np.int16)
    diagnostic_dir = (DIAGNOSTIC_DIR / f"task{task_id}_state{state_id}") if DIAGNOSTIC_DIR else None
    if diagnostic_dir is not None: diagnostic_dir.mkdir(parents=True, exist_ok=True)
    last_recomputed = np.full(256, -1, dtype=np.int32)
    done = False
    episode_id = f"task{task_id}_state{state_id}"
    try:
        env.reset(); obs = env.set_init_state(states[state_id])
        from experiments.kv_analysis.experiments.extract_libero_image import DEFAULT_STEP_ACTION
        for _ in range(10):
            obs, _, done, _ = env.step(DEFAULT_STEP_ACTION)
            if done: raise RuntimeError("Environment ended during 10 settling actions")
        limit = HORIZON if smoke_steps is None else int(smoke_steps)
        for step in range(limit):
            image = policy_image_from_observation(obs, True)
            pre_state = _sim_state_payload(env) if diagnostic_dir is not None else None
            choice_box, score_box = {}, {}
            if rolling is None:
                # One independent full refresh establishes every K/V source and
                # the initial task-attention ranking.
                sidecar = RefreshAttentionSidecar(model) if TASK_RELEVANCE_ENABLED else None
                tap = E3Block24Tap(dino)
                intervention = sidecar
            else:
                manager = AdaptiveRollingKVSkip(model, rolling, layout, capture_attention=TASK_RELEVANCE_ENABLED)
                def select(features):
                    scores, choice = choose_mask(features, projected, last_attention, bg_streak)
                    if not TASK_RELEVANCE_ENABLED:
                        if choice.get("detector_fallback", False):
                            # The declared detector fail-safe forces an independent
                            # full refresh; it supersedes selective-mask composition.
                            expected_fresh = np.ones(256, dtype=bool)
                        else:
                            expected_fresh = (choice["foreground"] | choice["bg_streak_refresh"] |
                                              choice.get("gripper_protected", np.zeros(256, dtype=bool)) |
                                              choice.get("temporally_unsafe", np.zeros(256, dtype=bool)))
                        if choice["attention_protected"].any() or not np.array_equal(choice["fresh"], expected_fresh):
                            raise RuntimeError("No-attention selection mask differs from declared semantic/gripper/streak selection or detector full-refresh fallback")
                    score_box["scores"] = scores; choice_box["choice"] = choice
                    manager.set_mask(choice["fresh"])
                tap = E3Block24Tap(dino, select)
                intervention = manager
            with tap:
                torch.cuda.reset_peak_memory_stats(torch.device("cuda:0"))
                pred, policy_ms, row_monitor = _policy_call(
                    model, processor, image, prompt, torch.device("cuda:0"), runtime["unnorm_key"],
                    intervention, monitor=True)
            if tap.calls != 1 or tap.features is None or tuple(tap.features.shape) != (1, 256, 1024):
                raise RuntimeError(f"Expected one native DINO [1,256,1024] capture; got {tap.calls}/{None if tap.features is None else tuple(tap.features.shape)}")
            if tuple(pred["layout"]["visual"]) != (1, 256):
                raise RuntimeError(f"LLM visual-token layout mismatch: {pred['layout']}")
            if row_monitor is None: raise RuntimeError("Projection row monitor was not active")
            if rolling is None:
                if TASK_RELEVANCE_ENABLED and (sidecar.scores is None or sidecar.scores.shape != (256,)):
                    raise RuntimeError("Initial full refresh did not capture layer-15 relevance")
                row_monitor.validate(prefill_length=pred["prefill_length"], projected_kv_rows=pred["prefill_length"])
                # Scores are also computed on the initial frame. The full refresh
                # resets per-token background streaks; only later consecutive BG
                # classifications count toward the five-step trigger.
                initial_scores = current_e3_probabilities(tap.features, projected)
                initial_fg = initial_scores.max(axis=0) >= THRESHOLD
                rolling = clone_prefill_cache(pred["cache"])
                layout = dict(pred["layout"])
                last_attention = sidecar.scores.copy() if TASK_RELEVANCE_ENABLED else None
                choice = {"foreground": initial_fg, "background": ~initial_fg,
                          "attention_protected": np.zeros(256, bool), "bg_streak_before": bg_streak.copy(),
                          "bg_streak_current": bg_streak.copy(), "bg_streak_refresh": np.zeros(256, bool),
                          "fresh": np.ones(256, bool), "reused": np.zeros(256, bool),
                          "bg_streak_after": np.zeros(256, np.int16),
                          "counts": {"foreground": int(initial_fg.sum()), "attention_protected": 0,
                                     "bg_streak_refresh": 0, "streak_attention_overlap": 0,
                                     "streak_foreground_overlap": 0, "fresh_union": 256, "reused": 0}}
                bg_streak[:] = 0
                last_recomputed[:] = step
                refresh_reason = "initial_full_refresh"
                source_versions = None
                attention_ms = float(sidecar.capture_ms or 0.0) if sidecar is not None else 0.0
                attention_row_error = sidecar.row_sum_max_error if sidecar is not None else None
                scores_for_record = initial_scores
                skipped_k = skipped_v = 0
            else:
                if "choice" not in choice_box: raise RuntimeError("Mask was not set before Llama prefill")
                choice = choice_box["choice"]
                scores_for_record = score_box["scores"]
                manager.validate(pred["cache"])
                row_monitor.validate(prefill_length=pred["prefill_length"],
                    projected_kv_rows=1 + int(choice["fresh"].sum()) +
                    (layout["language"][1] - layout["language"][0] + 1))
                source_versions = cache_identity_signature(manager.source)
                if cache_identity_signature(manager.source) != source_versions:
                    raise RuntimeError("Rolling K/V source storage changed during inference")
                layers = cache_layers(pred["cache"])
                # Manager validation checks reused/fresh K/V before attention;
                # verify the returned cache retains the selected rows too.
                vs = int(layout["visual"][0]); reused_positions = torch.as_tensor(
                    np.flatnonzero(choice["reused"]) + vs, dtype=torch.long, device=layers[0][0].device)
                for li, ((k_new, v_new), (k_old, v_old)) in enumerate(zip(layers, cache_layers(manager.source))):
                    if not torch.equal(k_new.index_select(2, reused_positions), k_old.index_select(2, reused_positions)):
                        raise RuntimeError(f"Layer {li}: reused K rows diverged from the last per-token source")
                    if not torch.equal(v_new.index_select(2, reused_positions), v_old.index_select(2, reused_positions)):
                        raise RuntimeError(f"Layer {li}: reused V rows diverged from the last per-token source")
                if TASK_RELEVANCE_ENABLED and (manager.scores is None or manager.scores.shape != (256,)):
                    raise RuntimeError("Current assembled-Q/K attention scores missing")
                rolling = pred["cache"]
                if TASK_RELEVANCE_ENABLED: last_attention = manager.scores.copy()
                attention_ms = float(manager.capture_ms or 0.0) if TASK_RELEVANCE_ENABLED else 0.0
                attention_row_error = manager.row_sum_max_error if TASK_RELEVANCE_ENABLED else None
                bg_streak = choice["bg_streak_after"].copy()
                last_recomputed[choice["fresh"]] = step
                skipped_k = sum(r["k_projected_rows"] for r in manager.diag["rows_by_layer"])
                skipped_v = sum(r["v_projected_rows"] for r in manager.diag["rows_by_layer"])
                expected_projected = (1 + int(choice["fresh"].sum()) +
                                      (layout["language"][1] - layout["language"][0] + 1)) * 32
                if skipped_k != expected_projected or skipped_v != expected_projected:
                    raise RuntimeError("Actual projected K/V row total did not match fresh-token mask")
                # Store omitted rows as actual savings in records.
                skipped_k = int(32 * (pred["prefill_length"] - (1 + int(choice["fresh"].sum()) +
                                  (layout["language"][1] - layout["language"][0] + 1))))
                skipped_v = skipped_k
                refresh_reason = "per_token_selective_rolling"
            action = _action_for_env(pred)
            age = np.maximum(step - last_recomputed, 0)
            row = {
                "episode_id": episode_id, "task_id": int(task_id), "state_id": int(state_id),
                "step": int(step), "arm": ARMS[0], "success_so_far": bool(done),
                "configuration": ("E3 global; pure semantic; rolling per-token; FG refreshed each decision; BG refreshed after 5 consecutive BG observations; task relevance and gripper protection disabled" if not TASK_RELEVANCE_ENABLED else "E3 global; rolling per-token; FG refreshed each decision; BG refreshed after 5 consecutive BG observations; layer15 top10% attention protection"),
                "refresh_reason": refresh_reason, "refresh_count": int(choice["counts"]["fresh_union"]),
                "semantic_fg_count": int(choice["counts"]["foreground"]),
                "attention_protected_count": int(choice["counts"]["attention_protected"]),
                "task_relevance_enabled": bool(TASK_RELEVANCE_ENABLED),
                "bg_streak_refresh_count": int(choice["counts"]["bg_streak_refresh"]),
                "streak_attention_overlap": int(choice["counts"]["streak_attention_overlap"]),
                "fresh_union_count": int(choice["counts"]["fresh_union"]),
                "reuse_candidate_count": int(choice["counts"]["reused"]),
                "actual_reused_tokens": int(choice["counts"]["reused"]),
                "actual_reuse_coverage": float(choice["counts"]["reused"] / 256),
                "k_projection_rows_skipped": skipped_k, "v_projection_rows_skipped": skipped_v,
                "token_age_max": int(age.max()), "token_age_mean": float(age.mean()),
                "bg_streak_max": int(choice["bg_streak_current"].max()),
                "bg_streak_due_indices": np.flatnonzero(choice["bg_streak_refresh"]).tolist(),
                "fresh_indices": np.flatnonzero(choice["fresh"]).tolist(),
                "reused_indices": np.flatnonzero(choice["reused"]).tolist(),
                "source_steps": last_recomputed.tolist(),
                "attention_source_step": int(step - 1) if step > 0 else None,
                "attention_capture_ms": attention_ms,
                "attention_row_sum_error": attention_row_error,
                "policy_latency_ms": float(policy_ms),
                "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(torch.device("cuda:0"))),
                "action_token_ids": pred["action_token_ids"],
                "policy_action": np.asarray(pred["policy_action"]).tolist(),
                "bg_streak_before": choice["bg_streak_before"].tolist(),
                "bg_streak_current": choice["bg_streak_current"].tolist(),
                "bg_streak_after": choice["bg_streak_after"].tolist(),
                "threshold": THRESHOLD, "run_fingerprint": RUN_FINGERPRINT,
            }
            if diagnostic_dir is not None:
                choice["source_steps"] = last_recomputed.copy()
                choice["token_age"] = age.copy()
                artifact = _save_decision_artifact(diagnostic_dir, step, image, pre_state, scores_for_record, choice,
                    pred["action_token_ids"], pred["policy_action"], action)
                row.update({"diagnostic_artifact": artifact["path"], "policy_rgb_sha256": artifact["policy_rgb_sha256"],
                            "pre_action_sim_state_sha256": artifact["pre_action_sim_state_sha256"],
                            "diagnostic_artifact_sha256": artifact["artifact_sha256"]})
            records.append(row)
            partial = OUT / "partial" / f"task{task_id}_state{state_id}.json"
            atomic_json(partial, {"status": "running", "task_id": task_id, "state_id": state_id,
                                  "steps_completed": len(records), "records": records})
            obs, _, done, _ = env.step(action.tolist())
            row["done_after_action"] = bool(done)
            partial_data = {"status": "running", "task_id": task_id, "state_id": state_id,
                            "steps_completed": len(records), "records": records}
            atomic_json(partial, partial_data)
            if done: break
        return {"status": "complete", "arm": ARMS[0], "task_id": int(task_id),
                "state_id": int(state_id), "success": bool(done), "steps": len(records),
                "termination": "success" if done else "horizon", "run_fingerprint": RUN_FINGERPRINT,
                "records": records}
    finally:
        env.close()


def main():
    import argparse
    global THRESHOLD, OUT, RUN_FINGERPRINT, TASK_RELEVANCE_ENABLED, DIAGNOSTIC_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run one 6-decision integration cycle")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--threshold", type=float, default=THRESHOLD,
                        help="External probability threshold; scoring remains sigmoid(cosine)")
    parser.add_argument("--disable-task-relevance", action="store_true", help="Pure semantic FG/BG selection; no attention sidecar or attention ranking")
    parser.add_argument("--diagnostic-dir", type=Path, default=None, help="Persist policy RGB, simulator states, masks, scores, actions and source provenance per decision")
    parser.add_argument("--output-dir", type=Path, default=OUT,
                        help="Separate output directory for this threshold run")
    args = parser.parse_args()
    if not 0.0 < args.threshold < 1.0:
        parser.error("--threshold must be between 0 and 1")
    THRESHOLD = float(args.threshold)
    TASK_RELEVANCE_ENABLED = not args.disable_task_relevance
    DIAGNOSTIC_DIR = args.diagnostic_dir.resolve() if args.diagnostic_dir else None
    OUT = args.output_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    model, processor, dino, runtime = base.load_components()
    runtime["unnorm_key"] = base.resolve_unnorm_key(model, "libero_spatial")
    cfg = {"experiment":"E3 global rolling background-streak refresh",
           "parent_run_fingerprint":BASE_FINGERPRINT, "runner_sha256":RUNNER_SHA,
           "e3_checkpoint_sha256":base.E3_SHA, "clip_checkpoint_sha256":base.CLIP_SHA,
           "openvla_revision":base.OPENVLA_REV, "tasks":list(TASKS), "states":list(STATES),
           "seed":SEED, "horizon":HORIZON, "threshold":THRESHOLD,
           "scoring":"same E3 RAW sigmoid(cosine) provider and threshold as published E3 global R5",
           "initial_step":"independent full K/V refresh",
           "foreground":f"refresh every decision where current E3 global score >= {THRESHOLD:.3f}",
           "background":"refresh a BG token on its fifth consecutive BG classification since its latest recomputation; counter resets when refreshed",
           "attention":("disabled: no task-relevance sidecar or ranking" if not TASK_RELEVANCE_ENABLED else "same 10% top task-relevance background protection; ranking uses previous decision's layer15 scores from assembled Q/K, current scores apply only to next decision"),
           "gripper_protection":"disabled",
           "task_relevance_enabled": bool(TASK_RELEVANCE_ENABLED),
           "attention_protected_patch_count_invariant": 0 if not TASK_RELEVANCE_ENABLED else None,
           "diagnostic_capture": bool(DIAGNOSTIC_DIR),
           "cache":"per-token rolling K/V; retained rows always come from their latest recomputation; no periodic full refresh",
           "note":("Task relevance disabled for this pure-semantic comparison; no attention scores are extracted or ranked." if not TASK_RELEVANCE_ENABLED else "The per-decision layer15 attention update carries forward the existing task-relevance mechanism under rolling cache semantics; this differs from R5's frozen-within-window scores.")}
    config_sha = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    RUN_FINGERPRINT = config_sha
    cfg["configuration_sha256"] = config_sha
    atomic_json(OUT / "configuration.json", cfg)
    atomic_json(OUT / "RUN_STATUS.json", {"status":"running", "stage":"six_step_smoke" if args.smoke else "nine_scenario_run",
        "run_fingerprint":config_sha, "parent_run_fingerprint":BASE_FINGERPRINT,
        "completed_scenarios":[], "total_scenarios":1 if args.smoke else 9,
        "updated_unix":time.time(), "resume_command":"python e3_bg_streak5.py --resume"})
    try:
        if args.smoke:
            ep = run_episode(4, 0, model, processor, dino, runtime, smoke_steps=6)
            if len(ep["records"]) != 6 or ep["records"][0]["refresh_reason"] != "initial_full_refresh":
                raise RuntimeError("Smoke lifecycle did not include six decisions and initial full refresh")
            if any(not np.isfinite(r["policy_latency_ms"]) for r in ep["records"]): raise RuntimeError("Nonfinite smoke timing")
            if not TASK_RELEVANCE_ENABLED and any(r["attention_protected_count"] != 0 for r in ep["records"]):
                raise RuntimeError("Pure-semantic smoke unexpectedly protected attention tokens")
            atomic_json(OUT / "smoke_validation.json", {"status":"passed", "steps":6, "task_relevance_enabled":TASK_RELEVANCE_ENABLED,
                "refresh_reasons":[r["refresh_reason"] for r in ep["records"]],
                "attention_protected_counts":[r["attention_protected_count"] for r in ep["records"]],
                "actual_reused_tokens":[r["actual_reused_tokens"] for r in ep["records"]],
                "bg_streak_refresh_counts":[r["bg_streak_refresh_count"] for r in ep["records"]],
                "k_projection_rows_skipped":[r["k_projection_rows_skipped"] for r in ep["records"]],
                "v_projection_rows_skipped":[r["v_projection_rows_skipped"] for r in ep["records"]],
                "initial_action_token_ids":ep["records"][0]["action_token_ids"],
                "source_policy":"rolling per-token latest computed; current step outputs only affect next decision"})
            atomic_json(OUT / "RUN_STATUS.json", {"status":"smoke_passed", "stage":"six_step_smoke",
                "run_fingerprint":config_sha, "updated_unix":time.time(), "smoke_validation":"smoke_validation.json"})
            return
        episodes = []
        status_path = OUT / "RUN_STATUS.json"
        order = [(t,s) for t in TASKS for s in STATES]
        for idx,(tid,sid) in enumerate(order):
            p = OUT / "episodes" / f"task{tid}_state{sid}.json"
            if args.resume and p.is_file():
                old=json.loads(p.read_text())
                if old.get("status")=="complete" and old.get("run_fingerprint")==config_sha:
                    episodes.append(old); continue
            atomic_json(status_path, {"status":"running", "stage":"nine_scenario_run",
                "run_fingerprint":config_sha, "active":{"task_id":tid,"state_id":sid},
                "completed_scenarios":[{"task_id":e["task_id"],"state_id":e["state_id"],"success":e["success"],"steps":e["steps"]} for e in episodes],
                "total_scenarios":9,"updated_unix":time.time(),"resume_command":"python e3_bg_streak5.py --resume"})
            ep=run_episode(tid,sid,model,processor,dino,runtime)
            ep["run_fingerprint"]=config_sha
            atomic_json(p,ep); episodes.append(ep)
        if len(episodes)!=9: raise RuntimeError(f"Expected 9 completed scenarios, got {len(episodes)}")
        flat=[r for e in episodes for r in e["records"]]
        k_skips=sum(r["k_projection_rows_skipped"] for r in flat)
        v_skips=sum(r["v_projection_rows_skipped"] for r in flat)
        summary={"status":"complete", "threshold":THRESHOLD, "run_fingerprint":config_sha, "parent_r5_fingerprint":BASE_FINGERPRINT,
            "scenario_count":9,"successes":sum(bool(e["success"]) for e in episodes),
            "success_rate":sum(bool(e["success"]) for e in episodes)/9,
            "mean_steps":float(np.mean([e["steps"] for e in episodes])),
            "policy_decisions":len(flat), "refresh_decisions":sum(r["refresh_reason"]!="per_token_selective_rolling" for r in flat),
            "actual_reused_visual_tokens":sum(r["actual_reused_tokens"] for r in flat),
            "actual_reuse_coverage_all_decisions":float(np.mean([r["actual_reuse_coverage"] for r in flat])),
            "mean_reuse_tokens_on_selective_decisions":float(np.mean([r["actual_reused_tokens"] for r in flat if r["refresh_reason"]=="per_token_selective_rolling"])),
            "actual_k_projection_rows_skipped":k_skips,"actual_v_projection_rows_skipped":v_skips,
            "mean_k_rows_skipped_per_decision":k_skips/len(flat),"mean_v_rows_skipped_per_decision":v_skips/len(flat),
            "mean_bg_streak_refreshes_per_decision":float(np.mean([r["bg_streak_refresh_count"] for r in flat])),
            "mean_attention_protected_per_decision":float(np.mean([r["attention_protected_count"] for r in flat])),
            "mean_semantic_fg_per_decision":float(np.mean([r["semantic_fg_count"] for r in flat])),
            "max_token_age":max(r["token_age_max"] for r in flat),
            "mean_policy_latency_ms":float(np.mean([r["policy_latency_ms"] for r in flat])),
            "mean_selective_policy_latency_ms":float(np.mean([r["policy_latency_ms"] for r in flat if r["refresh_reason"]=="per_token_selective_rolling"])),
            "scenario_results":[{"task_id":e["task_id"],"state_id":e["state_id"],"success":bool(e["success"]),"steps":e["steps"],
                "refresh_decisions":sum(r["refresh_reason"]!="per_token_selective_rolling" for r in e["records"]),
                "reuse_coverage_all_decisions":float(np.mean([r["actual_reuse_coverage"] for r in e["records"]])),
                "mean_latency_ms":float(np.mean([r["policy_latency_ms"] for r in e["records"]]))} for e in episodes],
            "comparability":"same task/state/seed/horizon/checkpoints as E3 R5; closed-loop trajectories diverge; comparison is scenario-paired, not identical observations",
            "interpretation_caveat":"Not an independent holdout; no inference speedup is implied by omitted projection rows."}
        atomic_json(OUT/"summary.json",summary)
        atomic_csv(OUT/"per_scenario_metrics.csv",summary["scenario_results"])
        atomic_csv(OUT/"per_decision_metrics.csv",flat)
        status={"status":"complete_pending_appendix", "stage":"nine_scenario_run", "run_fingerprint":config_sha,
            "completed_scenarios":summary["scenario_results"],"total_scenarios":9,"updated_unix":time.time(),
            "summary":"summary.json"}
        atomic_json(status_path,status)
        print(json.dumps(summary,indent=2),flush=True)
    except Exception as exc:
        atomic_json(OUT/"RUN_STATUS.json", {"status":"failed", "run_fingerprint":config_sha,
            "error":repr(exc),"traceback":traceback.format_exc(),"updated_unix":time.time(),
            "resume_command":"python e3_bg_streak5.py --resume"})
        raise


RUN_FINGERPRINT = hashlib.sha256((BASE_FINGERPRINT + RUNNER_SHA).encode()).hexdigest()
if __name__ == "__main__": main()
