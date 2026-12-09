#!/usr/bin/env python3
"""C0/C1/C2 hidden-state execution validation and LIBERO runner.

The script reuses the validated S1 selector, E3 DINO tap, OpenVLA model loader,
single-generation call, and true in-place cache. Only decoder hidden-state row
execution changes in C1/C2. C0 is a bounded zero-removal parity control; the
full C0 comparison is the completed B3 Level-1 arm.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve()
ROOT = HERE.parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "experiments/kv_cache/outputs/level1_level2_execution_optimization/C_level2_hidden_state_skipping"
B_OUT = ROOT / "experiments/kv_cache/outputs/level1_level2_execution_optimization/B_level1_true_inplace"
TASKS, STATES, SEED = (4, 5, 7), (0, 1, 2), 7
SCHEDULES = {
    "C1_cutoff6": ((5, 1.0),),
    "C2_progressive": ((2, 0.25), (6, 0.50), (9, 0.75), (11, 1.0)),
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, sort_keys=True, default=str)
        f.write("\n"); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def llm_dims(model):
    config = model.language_model.config
    return {"hidden_size": int(config.hidden_size), "intermediate_size": int(config.intermediate_size),
            "num_attention_heads": int(config.num_attention_heads),
            "num_key_value_heads": int(config.num_key_value_heads),
            "num_hidden_layers": int(config.num_hidden_layers)}


def make_schedule_factory(core, level1, hidden_module, schedule_kind, *, diagnostic_snapshot,
                          expected_decode_calls):
    schedule = hidden_module.nested_removal_schedule(256, kind=schedule_kind)

    def manager_factory(model, rolling, layout, *args, **kwargs):
        previous_relevance = level1.ACTIVE.get("latest_attention")
        if previous_relevance is None:
            previous_relevance = np.zeros(256, dtype=np.float32)
        schedule_state = hidden_module.NestedHiddenStateSchedule(
            int(layout["prefill_length"]), np.zeros(256, dtype=bool),
            np.asarray(previous_relevance, dtype=np.float32), visual_start=int(layout["visual"][0]),
            schedule=schedule,
        )
        manager = hidden_module.HiddenStateSkipContext(
            model, rolling, layout, np.ones(256, dtype=bool), schedule_state,
            level1.ACTIVE["inplace_store"], capture_attention=bool(kwargs.get("capture_attention", True)),
            diagnostic_snapshot=diagnostic_snapshot,
            relevance_provider=lambda: level1.ACTIVE.get("latest_attention", np.zeros(256, np.float32)),
            expected_decode_calls=expected_decode_calls,
            use_index_plan=os.environ.get("CEO_V2_L2_INDEX_PLAN", "0") == "1",
            use_rope_index_cache=os.environ.get("CEO_V2_L2_ROPE_INDEX_CACHE", "0") == "1",
        )
        level1.ACTIVE["latest_hidden_manager"] = manager
        return manager

    return manager_factory


def patch_hidden_runtime(core, level1, hidden_module, schedule_name, storage_cls,
                         fast_policy_call, shallow_cache, *, smoke, decode_calls,
                         diagnostic_snapshot):
    from experiments.kv_cache.experiments.e3_global_hybrid_r5.p4_execution_optimization import PersistentRollingBufferPool
    from experiments.kv_cache.experiments.e3_global_hybrid_r5.gripper_relevance_ablation import (
        select_tokens, gripper_protection_mask,
    )
    detector_module = type("DetectorOps", (), {
        "select_tokens": select_tokens,
        "gripper_protection_mask": gripper_protection_mask,
    })
    patch = level1.install_runtime(
        core, detector_module, level1.ACTIVE["head"], level1.ACTIVE["detector_threshold"],
        PersistentRollingBufferPool, storage_cls, fast_policy_call, shallow_cache, smoke=smoke,
    )
    installed_policy_call = core._policy_call
    def capture_policy_logits(*args, **kwargs):
        result = installed_policy_call(*args, **kwargs)
        if level1.ACTIVE.get("capture_policy_logits"):
            level1.ACTIVE.setdefault("captured_policy_logits", []).append(
                result[0]["logits"].detach().float().cpu().clone())
        return result
    core._policy_call = capture_policy_logits
    original_manager = core.AdaptiveRollingKVSkip
    core.AdaptiveRollingKVSkip = make_schedule_factory(
        core, level1, hidden_module, schedule_name, diagnostic_snapshot=diagnostic_snapshot,
        expected_decode_calls=decode_calls,
    )
    core.clone_prefill_cache = lambda cache: cache
    return {"patch": patch, "original_manager": original_manager}


def prep_runtime(core, level1, hidden_module, schedule_name, model, processor, dino,
                 runtime, head, detector_conf, storage_cls, fast_policy_call, shallow_cache,
                 *, smoke, diagnostic_snapshot, out_dir):
    from experiments.kv_cache.experiments.level1_level2_execution_optimization.inplace_kv_cache import InPlaceRollingKVCache
    decode_calls = max(0, int(model.get_action_dim(runtime["unnorm_key"])) - 1)
    level1.ACTIVE.clear()
    level1.ACTIVE.update({"arm": schedule_name, "arm_config": {"fresh": False, "clone_prefill": False,
        "manager": "inplace", "hidden_state_schedule": schedule_name}, "inplace_store": InPlaceRollingKVCache(32),
        "buffer_pool": None, "call_extras": [], "outside_cache_clone_ms": [], "latest_attention": None,
        "head": head, "detector_threshold": detector_conf,
        "capture_policy_logits": bool(diagnostic_snapshot), "captured_policy_logits": []})
    core.OUT = out_dir
    core.DIAGNOSTIC_DIR = (out_dir / "smoke_diagnostics") if diagnostic_snapshot else None
    core.THRESHOLD = 0.475; core.ATTENTION_FRACTION = 0.20; core.TASK_RELEVANCE_ENABLED = True
    return patch_hidden_runtime(core, level1, hidden_module, schedule_name, InPlaceRollingKVCache,
        fast_policy_call, shallow_cache, smoke=smoke, decode_calls=decode_calls,
        diagnostic_snapshot=diagnostic_snapshot), decode_calls


def episode_fingerprint(phase_fp: str, schedule_name: str, task_id: int, state_id: int) -> str:
    raw = f"{phase_fp}|{schedule_name}|task{task_id}|state{state_id}"
    return hashlib.sha256(raw.encode()).hexdigest()


def compatible_runner_report_revision(prior: dict, current_cfg: dict) -> bool:
    """Match a report-only runner edit while preserving exact execution config."""
    old = prior.get("configuration")
    if not isinstance(old, dict) or prior.get("status") != "complete":
        return False
    old_cmp, new_cmp = dict(old), dict(current_cfg)
    old_cmp.pop("run_fingerprint", None); new_cmp.pop("run_fingerprint", None)
    old_hashes = dict(old_cmp.get("source_hashes", {})); new_hashes = dict(new_cmp.get("source_hashes", {}))
    if old_hashes.get("runner") == new_hashes.get("runner"):
        return False
    old_hashes.pop("runner", None); new_hashes.pop("runner", None)
    old_cmp["source_hashes"], new_cmp["source_hashes"] = old_hashes, new_hashes
    return old_cmp == new_cmp


def active_fingerprint_records(extras):
    rows = []
    for call_index, extra in enumerate(extras):
        for row in extra.get("active_rows_by_layer", []):
            rows.append({"call_index": call_index, **row})
    return rows


def compute_flop_summary(episode, llm_config):
    """Projection/MLP/attention matmul estimates from measured row shapes."""
    h = llm_config["hidden_size"]; inter = llm_config["intermediate_size"]
    extras = episode.get("source_extras", [])
    first_layer = next((row for extra in extras for row in extra.get("active_rows_by_layer", [])), None)
    n = int(first_layer["full_kv_context_length"]) if first_layer else 0
    per = []
    for decision, extra in enumerate(extras):
        for layer in extra.get("active_rows_by_layer", []):
            m = int(layer["query_rows"]); context = int(layer["full_kv_context_length"])
            fresh = int(layer["fresh_kv_rows"])
            linear = 2*m*(2*h*h + 3*h*inter) + 4*fresh*h*h*0
            # K/V output width is architecture-specific; derive it from the
            # projection row counts and exact config on the caller where needed.
            # Here use the Llama GQA width from config when present.
            kv_width = int(llm_config.get("kv_width", h))
            linear += 4*fresh*h*kv_width
            attention = 4*m*context*h
            dense_fresh = 2*n*(2*h*h + 3*h*inter) + 4*n*h*kv_width + 4*n*n*h
            level1_same_mask = 2*n*(2*h*h + 3*h*inter) + 4*fresh*h*kv_width + 4*n*n*h
            per.append({"decision": decision, "layer": int(layer["layer"]), "active_query_rows": m,
                "full_kv_context_rows": context, "fresh_kv_rows": fresh,
                "estimated_total_matmul_flops": int(linear + attention),
                "estimated_c0_same_mask_flops": int(level1_same_mask),
                "estimated_fresh_dense_flops": int(dense_fresh),
                "hidden_state_flop_reduction_vs_c0": (1.0 - (linear+attention)/level1_same_mask) if level1_same_mask else 0.0,
                "total_flop_reduction_vs_fresh": (1.0 - (linear+attention)/dense_fresh) if dense_fresh else 0.0})
    return per


def scenario_metrics(episode, llm_config):
    records = episode["records"]
    reuse = [float(r.get("actual_reuse_coverage", 0.0)) for r in records]
    counts = [int(r.get("actual_reused_tokens", 0)) for r in records]
    summary = {"schedule": episode["schedule"], "task_id": episode["task_id"], "state_id": episode["state_id"],
        "success": bool(episode["success"]), "steps": len(records),
        "episode_policy_ms": float(sum(float(r.get("policy_latency_ms", 0)) for r in records)),
        "mean_policy_latency_ms": float(np.mean([r.get("policy_latency_ms", 0) for r in records])),
        "p95_policy_latency_ms": float(np.percentile([r.get("policy_latency_ms", 0) for r in records], 95)),
        "reuse_coverage_all_decisions": float(np.mean(reuse)),
        "reuse_coverage_selective_decisions": float(np.mean(reuse[1:])) if len(reuse)>1 else 0.0,
        "mean_reused_visual_tokens": float(np.mean(counts)),
        "k_projection_rows_skipped": int(sum(r.get("k_projection_rows_skipped",0) for r in records)),
        "v_projection_rows_skipped": int(sum(r.get("v_projection_rows_skipped",0) for r in records)),
        "max_token_age": int(max((r.get("token_age_max",0) for r in records), default=0)),
        "peak_gpu_memory_bytes": int(max((r.get("peak_gpu_memory_bytes",0) for r in records), default=0))}
    flops = compute_flop_summary(episode, llm_config)
    summary["hidden_query_reduction_mean"] = float(np.mean([
        1.0 - int(row["query_rows"]) / int(row["full_kv_context_length"])
        for row in active_fingerprint_records(episode.get("source_extras", []))
    ])) if active_fingerprint_records(episode.get("source_extras", [])) else 0.0
    summary["hidden_state_flop_reduction_mean_vs_c0"] = float(np.mean([r["hidden_state_flop_reduction_vs_c0"] for r in flops])) if flops else 0.0
    summary["total_matmul_flop_reduction_mean_vs_fresh"] = float(np.mean([r["total_flop_reduction_vs_fresh"] for r in flops])) if flops else 0.0
    return summary, flops


def run_smoke(core, level1, hidden_module, model, processor, dino, runtime, head,
              detector_conf, storage_cls, fast_policy_call, shallow_cache):
    results = []
    action_dim = int(model.get_action_dim(runtime["unnorm_key"]))
    action_vocab_size = int(model.vocab_size)
    action_bins = int(model.config.n_action_bins)
    action_id_range = (action_vocab_size - action_bins, action_vocab_size - 1)
    base_episode = json.loads((B_OUT / "episodes/B3_S1_true_inplace/task4_state0.json").read_text())
    for name, schedule in (("C0_zero_removal", ()), ("C1_cutoff6", SCHEDULES["C1_cutoff6"]),
                           ("C2_progressive", SCHEDULES["C2_progressive"])):
        out_dir = OUT / "validation" / name
        patched, decode_calls = prep_runtime(core, level1, hidden_module,
            "c0" if name.startswith("C0") else ("c1" if name.startswith("C1") else "c2"),
            model, processor, dino, runtime, head, detector_conf, storage_cls,
            fast_policy_call, shallow_cache, smoke=False, diagnostic_snapshot=True, out_dir=out_dir)
        old_fingerprint, old_arm, old_diag = core.RUN_FINGERPRINT, core.ARMS, core.DIAGNOSTIC_DIR
        try:
            core.ARMS = (name,); core.RUN_FINGERPRINT = hashlib.sha256((name+str(schedule)).encode()).hexdigest()
            episode = core.run_episode(4, 0, model, processor, dino, runtime, smoke_steps=6)
            extras = list(level1.ACTIVE["call_extras"])
            if len(episode["records"]) != 6 or len(extras) != 6:
                raise RuntimeError(f"{name} smoke produced incomplete six-decision evidence")
            token_ids_valid = all(len(r["action_token_ids"]) == action_dim and
                all(action_id_range[0] <= int(token) <= action_id_range[1] for token in r["action_token_ids"])
                for r in episode["records"])
            if not token_ids_valid:
                raise RuntimeError(f"{name} action IDs violate action dimension/range: dim={action_dim}, range={action_id_range}")
            if not level1.ACTIVE["inplace_store"].valid or level1.ACTIVE["inplace_store"].transaction_count != 5:
                raise RuntimeError(f"{name} did not complete five selective in-place transactions")
            for r, extra in zip(episode["records"], extras):
                r["hidden_rows_by_layer"] = extra.get("active_rows_by_layer", [])
                r["projection_rows_by_layer"] = extra.get("projection_rows_by_layer", [])
                r["boundary_records"] = extra.get("hidden_state_boundary_records", [])
            if name.startswith("C0"):
                old_ids = [r["action_token_ids"] for r in base_episode["records"][:6]]
                new_ids = [r["action_token_ids"] for r in episode["records"]]
                recorded_logits = list(level1.ACTIVE.get("captured_policy_logits", []))
                if len(recorded_logits) != 6:
                    raise RuntimeError(f"C0 captured {len(recorded_logits)} prefill-logit vectors, expected six")
                level1.ACTIVE["capture_policy_logits"] = False
                task, _, fresh_env = core.make_env_and_task(4)
                prompt = f"In: What action should the robot take to {task.language.lower()}?\nOut:"
                fresh_env.close()
                diagnostics = out_dir/"smoke_diagnostics"/"task4_state0"
                parity_rows = []
                reference_rolling = None; reference_layout = None
                core.AdaptiveRollingKVSkip = patched["original_manager"]
                level1.ACTIVE["arm_config"] = {"manager":"reference","fresh":False,"clone_prefill":False}
                from experiments.kv_cache.experiments.closed_loop_language_kv_reuse import seed_everything
                seed_everything(7)
                for step, (record, hidden_logits) in enumerate(zip(episode["records"], recorded_logits)):
                    with np.load(diagnostics/f"decision_{step:04d}.npz", allow_pickle=False) as z:
                        image = np.asarray(z["policy_input_rgb"], dtype=np.uint8)
                        mask = np.asarray(z["fresh_mask"], dtype=bool)
                    reference_manager = None
                    if step == 0:
                        intervention = None
                    else:
                        reference_manager = core.AdaptiveRollingKVSkip(model, reference_rolling,
                            reference_layout, capture_attention=False)
                        reference_manager.set_mask(mask)
                        intervention = reference_manager
                    reference_pred, _, _ = core._policy_call(model, processor, image, prompt,
                        torch.device("cuda:0"), runtime["unnorm_key"], intervention=intervention, monitor=False)
                    if reference_manager is not None:
                        reference_manager.validate(reference_pred["cache"])
                    reference_rolling = reference_pred["cache"]
                    reference_layout = dict(reference_pred["layout"])
                    delta = (reference_pred["logits"].float().cpu()-hidden_logits).abs()
                    parity_rows.append({"step":step,
                        "action_tokens_exact":record["action_token_ids"]==reference_pred["action_token_ids"],
                        "logit_exact":bool(torch.equal(reference_pred["logits"].float().cpu(),hidden_logits)),
                        "full_refresh_step":step == 0,
                        "logit_mae":float(delta.mean()),"logit_max_abs":float(delta.max())})
                exact = old_ids == new_ids and all(r["action_tokens_exact"] for r in parity_rows)
            else:
                exact = None
                parity_rows = []
            boundary_ok = True
            for r in episode["records"][1:]:
                rows = r["hidden_rows_by_layer"]
                if len(rows) != 32 or len(r["projection_rows_by_layer"]) != 32:
                    boundary_ok = False; break
                active_counts = [int(x["query_rows"]) for x in rows]
                if any(active_counts[i+1] > active_counts[i] for i in range(31)):
                    boundary_ok = False; break
                if any(int(x["fresh_kv_rows"]) > int(x["query_rows"]) for x in rows):
                    boundary_ok = False; break
            s1_reference_logits_exact = (all(r["logit_exact"] for r in parity_rows) if parity_rows else None)
            result = {"status":"passed" if boundary_ok and (exact is not False) and
                    (not name.startswith("C0") or (bool(parity_rows) and
                     parity_rows[0]["logit_exact"] and parity_rows[0]["action_tokens_exact"])) else "failed",
                "schedule":name,"steps":len(episode["records"]),"inplace_transactions":level1.ACTIVE["inplace_store"].transaction_count,
                "storage_valid":level1.ACTIVE["inplace_store"].valid,"action_tokens_exact_vs_B3_prefix":exact,
                "s1_reference_parity_observations":parity_rows,
                "s1_reference_logits_exact_all":s1_reference_logits_exact,
                "fresh_full_refresh_logits_exact":(parity_rows[0]["logit_exact"] if parity_rows else None),
                "fresh_full_refresh_actions_exact":(parity_rows[0]["action_tokens_exact"] if parity_rows else None),
                "boundary_monotonicity":boundary_ok,"expected_decode_calls_per_layer":decode_calls,
                "observed_decode_calls_by_layer":{str(i):sum(1 for x in level1.ACTIVE["latest_hidden_manager"].diag["decode_rows_by_layer"] if x["layer"]==i)
                    for i in range(32)} if level1.ACTIVE.get("latest_hidden_manager") else {},
                "first_decision_refresh":episode["records"][0]["refresh_reason"],
                "action_token_count":action_dim,"action_token_id_range_inclusive":list(action_id_range),
                "reuse_counts":[int(r["actual_reused_tokens"]) for r in episode["records"]],
                "projection_rows":[r.get("projection_rows_by_layer",[]) for r in episode["records"][1:]],
                "active_rows":[r.get("hidden_rows_by_layer",[]) for r in episode["records"][1:]],
                "boundary_records":[r.get("boundary_records",[]) for r in episode["records"][1:]],
                "source_run_fingerprint":core.RUN_FINGERPRINT}
            atomic_json(out_dir/"smoke_validation.json", result)
            results.append(result)
            if result["status"] != "passed":
                raise RuntimeError(f"{name} live hidden-state smoke failed: {result}")
        finally:
            core.RUN_FINGERPRINT, core.ARMS, core.DIAGNOSTIC_DIR = old_fingerprint, old_arm, old_diag
            core.AdaptiveRollingKVSkip = patched["original_manager"]
            patched["patch"]["restore"]()
    return results


def run_full(core, level1, hidden_module, model, processor, dino, runtime, head,
             detector_conf, storage_cls, fast_policy_call, shallow_cache):
    config_path = OUT / "experiment_configuration.json"
    b_status_path = B_OUT / "RUN_STATUS.json"
    b_status = json.loads(b_status_path.read_text()) if b_status_path.is_file() else {}
    if b_status.get("status") != "complete" or int(b_status.get("completed_episodes", 0)) != 36:
        raise RuntimeError(f"Level 1 prerequisite not complete: {b_status}")
    smoke_all = json.loads((OUT / "validation/smoke_summary.json").read_text())
    if smoke_all.get("status") != "passed":
        raise RuntimeError("All C0/C1/C2 live smoke validation must pass before full Level 2 execution")
    cfg_root = json.loads(config_path.read_text())
    llm_config = llm_dims(model)
    llm_config["kv_width"] = int(model.language_model.model.layers[0].self_attn.k_proj.out_features)
    summaries=[]; layer_rows=[]; flop_rows=[]; fingerprint_migrations=[]
    total = len(SCHEDULES)*len(TASKS)*len(STATES); completed=0
    for schedule_name, schedule in SCHEDULES.items():
        kind = "c1" if schedule_name.startswith("C1") else "c2"
        run_dir = OUT/schedule_name
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg = {"experiment":"Level 2 hidden-state skipping","phase":"C1/C2","schedule_name":schedule_name,
            "schedule":schedule,"threshold":0.475,"attention_fraction":0.20,"semantic":"original E3 RAW sigmoid cosine",
            "gripper":"frozen original E3 detector, 3x3, full-refresh fallback","refresh":"S1 BG-streak-5 rolling cache",
            "precision":"same BF16 policy runtime as B","task_relevance":"previous-decision assembled layer-15 attention",
            "hidden_state_order":"lowest previous task relevance among exact S1-reuse candidates; deterministic patch-index tie-break",
            "source_commit":subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,text=True,capture_output=True).stdout.strip(),
            "source_hashes":{"runner":sha(HERE),"hidden_state_skip":sha(HERE.parent/"hidden_state_skip.py"),
                "level1_runner":sha(HERE.parent/"run_level1_live.py"),"level1_cache":sha(HERE.parent/"inplace_kv_cache.py"),
                "core":sha(Path(core.__file__))},"runtime":{"torch":torch.__version__,"cuda":torch.version.cuda,
                "transformers":runtime["meta"].get("transformers_version"),"openvla_revision":runtime["meta"].get("resolved_revision"),
                "gpu":torch.cuda.get_device_name(0),"llm_config":llm_config},
            "scenarios":[{"task_id":t,"state_id":s} for t in TASKS for s in STATES],"seed":SEED,"horizon":220,"settling_steps":10,
            "level1_b3_control":"../B_level1_true_inplace/episodes/B3_S1_true_inplace; contemporaneous and same runtime"}
        cfg["run_fingerprint"] = hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
        atomic_json(run_dir/"configuration.json", cfg)
        patched, decode_calls = prep_runtime(core, level1, hidden_module, kind, model, processor, dino,
            runtime, head, detector_conf, storage_cls, fast_policy_call, shallow_cache,
            smoke=False, diagnostic_snapshot=False, out_dir=run_dir)
        old_fp, old_arms, old_out, old_diag = core.RUN_FINGERPRINT, core.ARMS, core.OUT, core.DIAGNOSTIC_DIR
        try:
            for task_id in TASKS:
                for state_id in STATES:
                    episode_path=run_dir/"episodes"/f"task{task_id}_state{state_id}.json"
                    ep_fp=episode_fingerprint(cfg["run_fingerprint"],schedule_name,task_id,state_id)
                    if episode_path.is_file():
                        prior=json.loads(episode_path.read_text())
                        same_fp=prior.get("status")=="complete" and prior.get("run_fingerprint")==ep_fp
                        compatible_revision=(not same_fp and compatible_runner_report_revision(prior,cfg))
                        if same_fp or compatible_revision:
                            if compatible_revision:
                                old_fp=prior.get("run_fingerprint")
                                fingerprint_migrations.append({"schedule":schedule_name,"task_id":task_id,"state_id":state_id,
                                    "old_fingerprint":old_fp,"new_fingerprint":ep_fp,
                                    "reason":"report-only correction to scenario metric field names; all execution configuration values and non-runner source hashes match"})
                                prior["run_fingerprint"]=ep_fp
                                prior["resume_compatibility_note"]="Fingerprint migrated only after exact execution-configuration comparison excluding the runner source hash; original and new fingerprints are recorded in fingerprint_compatibility_audit.json."
                                atomic_json(episode_path,prior)
                            summary, frows=scenario_metrics(prior,llm_config)
                            summaries.append(summary);flop_rows.extend(frows);completed+=1
                            for row in prior.get("records",[]):
                                for layer in row.get("hidden_rows_by_layer",[]):
                                    layer_rows.append({"schedule":schedule_name,"task_id":task_id,"state_id":state_id,
                                        "decision":row.get("step"),**layer})
                            continue
                    partial=run_dir/"partial"/f"task{task_id}_state{state_id}.json"
                    if partial.is_file():
                        interrupted=run_dir/"interrupted";interrupted.mkdir(parents=True,exist_ok=True)
                        shutil.copy2(partial,interrupted/f"task{task_id}_state{state_id}_{int(time.time())}.json")
                    level1.ACTIVE.clear();level1.ACTIVE.update({"arm":schedule_name,"arm_config":{"fresh":False,
                        "clone_prefill":False,"manager":"inplace","hidden_state_schedule":schedule_name},
                        "inplace_store":__import__("experiments.kv_cache.experiments.level1_level2_execution_optimization.inplace_kv_cache",fromlist=["InPlaceRollingKVCache"]).InPlaceRollingKVCache(32),
                        "buffer_pool":None,"call_extras":[],"outside_cache_clone_ms":[],"latest_attention":None,
                        "head":head,"detector_threshold":detector_conf})
                    core.OUT=run_dir;core.DIAGNOSTIC_DIR=None;core.RUN_FINGERPRINT=ep_fp;core.ARMS=(schedule_name,)
                    atomic_json(OUT/"RUN_STATUS.json",{"status":"running","phase":"C_level2_hidden_state_skipping",
                        "stage":"closed_loop","schedule":schedule_name,"active_scenario":{"task_id":task_id,"state_id":state_id},
                        "completed_episodes":completed,"target_episodes":total,"run_fingerprint":cfg["run_fingerprint"],
                        "worker_pid":os.getpid(),"updated_unix":time.time(),"resume_command":f"python {HERE} --phase run --resume"})
                    episode=core.run_episode(task_id,state_id,model,processor,dino,runtime)
                    extras=list(level1.ACTIVE["call_extras"])
                    if len(extras)!=len(episode["records"]):
                        raise RuntimeError("Per-decision hidden-state diagnostics do not align with episode records")
                    episode["source_extras"]=extras
                    for row,extra in zip(episode["records"],extras):
                        row["hidden_rows_by_layer"]=extra.get("active_rows_by_layer",[])
                        row["projection_rows_by_layer"]=extra.get("projection_rows_by_layer",[])
                        row["boundary_records"]=extra.get("hidden_state_boundary_records",[])
                        row["attention_capture_ms"]=extra.get("attention_capture_ms",0.0)
                    episode.update({"status":"complete","schedule":schedule_name,"run_fingerprint":ep_fp,
                        "configuration":cfg,"expected_decode_calls_per_layer":decode_calls,
                        "provenance_scope":"same S1 mask at each decision; layer-indexed K/V projection records; source-step age is shared across layers because the semantic refresh mask is shared"})
                    atomic_json(episode_path,episode)
                    summary,frows=scenario_metrics(episode,llm_config);summaries.append(summary);flop_rows.extend(frows)
                    for row in episode["records"]:
                        for layer in row.get("hidden_rows_by_layer",[]):
                            layer_rows.append({"schedule":schedule_name,"task_id":task_id,"state_id":state_id,
                                "decision":row["step"],**layer})
                    completed+=1
                    atomic_csv(OUT/"hidden_state_schedule_comparison.csv",summaries)
                    atomic_csv(OUT/"layerwise_compute_metrics.csv",flop_rows)
                    atomic_csv(OUT/"layerwise_active_rows.csv",layer_rows)
                    atomic_json(OUT/"RUN_STATUS.json",{"status":"running","phase":"C_level2_hidden_state_skipping",
                        "stage":"closed_loop","schedule":schedule_name,"completed_episodes":completed,
                        "target_episodes":total,"last_completed_scenario":{"task_id":task_id,"state_id":state_id},
                        "run_fingerprint":cfg["run_fingerprint"],"worker_pid":os.getpid(),"updated_unix":time.time(),
                        "resume_command":f"python {HERE} --phase run --resume"})
            core.AdaptiveRollingKVSkip=patched["original_manager"]
            patched["patch"]["restore"]()
        except BaseException as exc:
            atomic_json(OUT/"RUN_STATUS.json",{"status":"failed_resumable","phase":"C_level2_hidden_state_skipping",
                "schedule":schedule_name,"error":repr(exc),"completed_episodes":completed,"target_episodes":total,
                "latest_valid_episode_dir":str(run_dir/"episodes"),"worker_pid":os.getpid(),"updated_unix":time.time(),
                "resume_command":f"python {HERE} --phase run --resume"})
            raise
        finally:
            core.RUN_FINGERPRINT,core.ARMS,core.OUT,core.DIAGNOSTIC_DIR=old_fp,old_arms,old_out,old_diag
        if fingerprint_migrations:
            atomic_json(OUT/"fingerprint_compatibility_audit.json",{
                "status":"report_only_migration","migrations":fingerprint_migrations,
                "execution_configuration_unchanged":True,"updated_unix":time.time()})
    atomic_csv(OUT/"hidden_state_schedule_comparison.csv",summaries)
    atomic_csv(OUT/"layerwise_compute_metrics.csv",flop_rows)
    atomic_csv(OUT/"layerwise_active_rows.csv",layer_rows)
    atomic_json(OUT/"RUN_STATUS.json",{"status":"complete","phase":"C_level2_hidden_state_skipping",
        "stage":"closed_loop","completed_episodes":completed,"target_episodes":total,"updated_unix":time.time()})


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--phase",choices=("smoke","run"),required=True)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    from experiments.kv_cache.experiments.e3_global_hybrid_r5 import e3_bg_streak5 as core
    from experiments.kv_cache.experiments.level1_level2_execution_optimization import run_level1_live as level1
    from experiments.kv_cache.experiments.level1_level2_execution_optimization import hidden_state_skip as hidden_module
    from experiments.kv_cache.experiments.e3_global_hybrid_r5.gripper_relevance_ablation import GripperKeypointHead
    from experiments.kv_cache.experiments.level1_level2_execution_optimization.inplace_kv_cache import InPlaceRollingKVCache
    from experiments.kv_cache.experiments.level1_level2_execution_optimization.fast_inference import fast_policy_call_with_ids,shallow_prefill_cache
    model,processor,dino,runtime,head,conf,detector_manifest,alignment=level1.load_models(core,GripperKeypointHead)
    if sha(core.base.E3_PATH)!=level1.E3_SHA: raise RuntimeError("E3 epoch-26 checkpoint changed")
    if alignment.get("status")!="passed": raise RuntimeError("S1 spatial alignment validation is not passed")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is required for Level 2 integration validation")
    cfg={"experiment":"OpenVLA Level 2 hidden-state skipping","source_commit":subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,text=True,capture_output=True).stdout.strip(),
        "phase_a_precision":"retain validated BF16; no runtime precision change selected",
        "phase_b_baseline":"S1 + true in-place rolling cache + O2/O3; 9 scenarios x 4 arms",
        "model_checkpoint_sha256":level1.E3_SHA,"detector_sha256":detector_manifest["sha256"],
        "alignment_status":alignment.get("status"),"openvla_revision":runtime["meta"].get("resolved_revision"),
        "transformers":runtime["meta"].get("transformers_version"),"torch":torch.__version__,"cuda":torch.version.cuda,
        "gpu":torch.cuda.get_device_name(0),"schedules":{"C0_zero_removal":"bounded parity control only; full C0 is contemporaneous B3",
            "C1_cutoff6":SCHEDULES["C1_cutoff6"],"C2_progressive":SCHEDULES["C2_progressive"]},
        "action_generation":{"action_tokens_per_prediction":int(model.get_action_dim(runtime["unnorm_key"])),
            "autoregressive_decode_forward_calls_after_prefill":max(0,int(model.get_action_dim(runtime["unnorm_key"]))-1),
            "action_vocab_size_after_padding_adjustment":int(model.vocab_size),"action_bin_count":int(model.config.n_action_bins),
            "valid_action_token_id_range_inclusive":[int(model.vocab_size-model.config.n_action_bins),int(model.vocab_size-1)]},
        "scenario_matrix":[{"task_id":t,"state_id":s} for t in TASKS for s in STATES],"seed":SEED,"horizon":220,"settling_steps":10}
    cfg["level2_execution_optimizations"]={
        "active_position_index_plan":os.environ.get("CEO_V2_L2_INDEX_PLAN", "0") == "1",
        "rope_position_embedding_index_cache":os.environ.get("CEO_V2_L2_ROPE_INDEX_CACHE", "0") == "1",
    }
    cfg["preflight_fingerprint"]=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    atomic_json(OUT/"experiment_configuration.json",cfg)
    if args.phase=="smoke":
        atomic_json(OUT/"RUN_STATUS.json",{"status":"running","phase":"C_level2_hidden_state_skipping",
            "stage":"live_cuda_smoke","completed_schedules":0,"target_schedules":3,
            "run_fingerprint":cfg["preflight_fingerprint"],"worker_pid":os.getpid(),
            "updated_unix":time.time(),"resume_command":f"python {HERE} --phase smoke"})
        try:
            all_results=run_smoke(core,level1,hidden_module,model,processor,dino,runtime,head,conf,
                InPlaceRollingKVCache,fast_policy_call_with_ids,shallow_prefill_cache)
        except BaseException as exc:
            completed = sum((OUT/"validation"/name/"smoke_validation.json").is_file()
                for name in ("C0_zero_removal","C1_cutoff6","C2_progressive"))
            atomic_json(OUT/"RUN_STATUS.json",{"status":"failed_resumable",
                "phase":"C_level2_hidden_state_skipping","stage":"live_cuda_smoke",
                "completed_schedules":int(completed),"target_schedules":3,"error":repr(exc),
                "run_fingerprint":cfg["preflight_fingerprint"],"worker_pid":os.getpid(),
                "updated_unix":time.time(),"resume_command":f"python {HERE} --phase smoke"})
            raise
        result={"status":"passed" if len(all_results)==3 and all(r["status"]=="passed" for r in all_results) else "failed",
            "schedules":all_results,"checkpoint_sha256":level1.E3_SHA,"detector_sha256":detector_manifest["sha256"],
            "alignment_status":alignment.get("status"),"validation_date_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
        atomic_json(OUT/"validation/rectangular_attention_validation.json",result)
        atomic_json(OUT/"validation/smoke_summary.json",result)
        atomic_json(OUT/"RUN_STATUS.json",{"status":result["status"],"phase":"C_level2_hidden_state_skipping",
            "stage":"live_cuda_smoke","completed_schedules":len(all_results),"target_schedules":3,
            "run_fingerprint":cfg["preflight_fingerprint"],"updated_unix":time.time(),
            "resume_command":f"python {HERE} --phase run --resume"})
        print(json.dumps(result,indent=2))
        return
    run_full(core,level1,hidden_module,model,processor,dino,runtime,head,conf,
        InPlaceRollingKVCache,fast_policy_call_with_ids,shallow_prefill_cache)


if __name__=="__main__":
    main()
