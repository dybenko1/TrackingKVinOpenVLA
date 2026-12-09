"""Apply a resumable nine-scenario harness patch to the pinned official runner."""
from __future__ import annotations
import argparse
import subprocess
from pathlib import Path

UPSTREAM_SHA = "a4909880573868dee2769343d52e793c0341678b"


def replace_once(path: Path, old: str, new: str) -> None:
    source = path.read_text()
    if new in source:
        return
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"Expected one source anchor in {path}, found {count}: {old[:100]!r}")
    path.write_text(source.replace(old, new, 1))


def apply(source_root: Path) -> None:
    source_root = source_root.resolve()
    repo = source_root.parents[1]
    got = subprocess.check_output(["git", "-c", "safe.directory=*", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if got != UPSTREAM_SHA:
        raise RuntimeError(f"Expected official VLA-Cache {UPSTREAM_SHA}, got {got}")
    runner = source_root / "experiments/robot/libero/run_libero_eval.py"
    # The pinned reference tree persists V1's overlay. Extend that runner in
    # place instead of applying pristine-upstream anchors a second time.
    if "VLA_CACHE_CONDITION" in runner.read_text():
        replace_once(runner,
            '    if condition not in {"V0-Fresh", "V0-Cache", "V1-E3"}:\n'
            '        raise ValueError(f"Unknown VLA_CACHE_CONDITION={condition!r}")\n'
            '    cfg.use_vla_cache = condition != "V0-Fresh"\n'
            '    cfg.e3_semantic_selector = condition == "V1-E3"\n',
            '    if condition not in {"V0-Fresh", "V0-Cache", "V1-E3", "V2-E3-Gripper"}:\n'
            '        raise ValueError(f"Unknown VLA_CACHE_CONDITION={condition!r}")\n'
            '    cfg.use_vla_cache = condition != "V0-Fresh"\n'
            '    cfg.e3_semantic_selector = condition in {"V1-E3", "V2-E3-Gripper"}\n'
            '    cfg.e3_gripper_protection = condition == "V2-E3-Gripper"\n')
        replace_once(runner,
            '        cfg.e3_runtime = e3_runtime\n',
            '        cfg.e3_runtime = e3_runtime\n'
            '    if cfg.e3_gripper_protection:\n'
            '        from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.gripper_runtime import load_gripper_detector\n'
            '        cfg.gripper_detector, cfg.gripper_detector_manifest = load_gripper_detector()\n'
            '        cfg.gripper_confidence_threshold = float(cfg.gripper_detector_manifest["confidence_threshold"])\n')
        replace_once(runner,
            '                        "e3_task_relevance_ms": float(trace.task_relevance_ms) if trace is not None else None,\n',
            '                        "e3_task_relevance_ms": float(trace.task_relevance_ms) if trace is not None else None,\n'
            '                        "gripper_detection_ms": float(trace.gripper_detection_ms) if trace is not None else None,\n'
            '                        "gripper_detection_valid": trace.gripper_valid if trace is not None else None,\n'
            '                        "gripper_confidence": trace.gripper_confidence if trace is not None else None,\n'
            '                        "gripper_protected_tokens": int(trace.gripper_protected_tokens) if trace is not None else 0,\n')
        replace_once(runner,
            '                        "full_refresh_decision": bool(full_refresh_decision),\n',
            '                        "full_refresh_decision": bool(full_refresh_decision or (trace is not None and trace.full_refresh_fallback)),\n')
        return
    replace_once(runner, "import os\nimport sys\n", "import os\nimport sys\nimport csv\nimport json\nimport time\nimport torch\n")
    replace_once(runner,
        "    # Set random seed\n    set_seed_everywhere(cfg.seed)\n",
        '''    condition = os.environ.get("VLA_CACHE_CONDITION", "V0-Cache")
    if condition not in {"V0-Fresh", "V0-Cache", "V1-E3", "V2-E3-Gripper"}:
        raise ValueError(f"Unknown VLA_CACHE_CONDITION={condition!r}")
    cfg.use_vla_cache = condition != "V0-Fresh"
    cfg.e3_semantic_selector = condition in {"V1-E3", "V2-E3-Gripper"}
    cfg.e3_gripper_protection = condition == "V2-E3-Gripper"
    cfg.pretrained_checkpoint = os.environ.get("VLA_CACHE_CHECKPOINT", cfg.pretrained_checkpoint)
    out_dir = Path(os.environ.get("VLA_CACHE_RUN_DIR", "./experiments/logs/vla_cache_semantic_fgbg"))
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "scenario_results.jsonl"
    decision_path = out_dir / "decision_metrics.jsonl"
    completed = set()
    if result_path.is_file():
        for line in result_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("condition") == condition and row.get("episode_status") == "complete":
                    completed.add((int(row["task_id"]), int(row["initial_state_id"])))
    set_seed_everywhere(cfg.seed)
''')
    replace_once(runner,
        "    # Load model\n    model = get_model(cfg)\n",
        '''    # Load the original VLA-Cache OpenVLA model. Each condition runs in a fresh process.
    model = get_model(cfg)
    from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.integration import ProjectionRowMonitor
    projection_monitor = ProjectionRowMonitor(model)
    e3_runtime = None
    if cfg.e3_semantic_selector:
        from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.e3_runtime import load_e3_runtime
        e3_runtime = load_e3_runtime(model)
        cfg.e3_runtime = e3_runtime
    if cfg.e3_gripper_protection:
        from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.gripper_runtime import load_gripper_detector
        cfg.gripper_detector, cfg.gripper_detector_manifest = load_gripper_detector()
        cfg.gripper_confidence_threshold = float(cfg.gripper_detector_manifest["confidence_threshold"])
    if cfg.e3_gripper_protection:
        from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.gripper_runtime import load_gripper_detector
        cfg.gripper_detector, cfg.gripper_detector_manifest = load_gripper_detector()
''')
    replace_once(runner,
        "    for task_id in tqdm.tqdm(range(num_tasks_in_suite)):\n",
        "    for task_id in tqdm.tqdm((4, 5, 7)):\n")
    replace_once(runner,
        "        # Start episodes\n        task_episodes, task_successes = 0, 0\n        for episode_idx in tqdm.tqdm(range(cfg.num_trials_per_task)):\n",
        '''        # Fixed initial-state IDs define the established nine-scenario matrix.
        task_prior = [row for (prior_task, _), row in latest_complete.items() if prior_task == task_id]
        task_episodes = len(task_prior)
        task_successes = sum(bool(row["success"]) for row in task_prior)
        for episode_idx, initial_state_id in enumerate((0, 1, 2)):
            if (task_id, initial_state_id) in completed:
                print(f"Skipping completed {condition} task={task_id} state={initial_state_id}")
                continue
''')
    replace_once(runner,
        "            obs = env.set_init_state(initial_states[episode_idx])\n",
        "            obs = env.set_init_state(initial_states[initial_state_id])\n")
    replace_once(runner,
        "    total_episodes, total_successes = 0, 0\n    for task_id in tqdm.tqdm((4, 5, 7)):\n",
        '''    latest_complete = {}
    if result_path.is_file():
        for line in result_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("condition") == condition and row.get("episode_status") == "complete":
                latest_complete[(int(row["task_id"]), int(row["initial_state_id"]))] = row
    total_episodes = len(latest_complete)
    total_successes = sum(bool(row["success"]) for row in latest_complete.values())
    for task_id in tqdm.tqdm((4, 5, 7)):
''')
    replace_once(runner,
        "            last_caches = None\n",
        '''            last_caches = None
            if e3_runtime is not None:
                from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.e3_runtime import projected_queries_for_task
                cfg.e3_projected_queries = projected_queries_for_task(task_description, e3_runtime)
            episode_start = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            decision_latencies_ms = []
            episode_decision_rows = []
            episode_error = None
            policy_decisions = 0
            successful = False
''')
    replace_once(runner,
        "            while t < max_steps + cfg.num_steps_wait:\n",
        "            done = False\n            while t < max_steps + cfg.num_steps_wait:\n")
    replace_once(runner,
        '''                    action, last_caches, result_image = get_action(
                        cfg,
                        model,
                        observation,
                        task_description,
                        processor=processor,
                        last_caches=last_caches,
                    )
''',
        '''                    full_refresh_decision = last_caches is None
                    projection_monitor.clear()
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    call_start = time.perf_counter()
                    action, last_caches, result_image = get_action(
                        cfg, model, observation, task_description,
                        processor=processor, last_caches=last_caches,
                    )
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    call_ms = (time.perf_counter() - call_start) * 1000.0
                    projection_counts = projection_monitor.snapshot()
                    decision_latencies_ms.append(call_ms)
                    policy_decisions += 1
                    trace = getattr(cfg, "e3_last_trace", None) if cfg.e3_semantic_selector else None
                    reusable = getattr(model.language_model.config, "reusable_patches", None) if cfg.use_vla_cache else None
                    if trace is not None:
                        fg_count = int(trace.foreground.sum())
                        candidate_count = len(trace.background_candidates or [])
                        reusable_positions = list(trace.reusable_lm_positions or [])
                    else:
                        fg_count = None
                        candidate_count = None
                        reusable_positions = [] if reusable is None else [int(x) for x in reusable.detach().cpu().tolist()]
                    prompt_rows = projection_counts["prompt_sequence_rows"] or 0
                    effective_reuse_fraction = (
                        projection_counts["kv_projection_rows_omitted_across_pruning_layers"]
                        / max(1, 2 * len(projection_counts["pruning_layer_rows"]) * prompt_rows)
                    )
                    episode_decision_rows.append({
                        "condition": condition, "task_id": int(task_id),
                        "initial_state_id": int(initial_state_id), "policy_decision": policy_decisions - 1,
                        "policy_latency_ms": float(call_ms), "semantic_fg_tokens": fg_count,
                        "selector_candidate_bg_tokens": candidate_count,
                        "full_refresh_decision": bool(full_refresh_decision),
                        "official_reusable_lm_positions": reusable_positions,
                        "official_reusable_visual_tokens": len(reusable_positions),
                        "projection_measurements": projection_counts,
                        "effective_kv_projection_reuse_fraction": float(effective_reuse_fraction),
                        "e3_scoring_ms": float(trace.scoring_ms) if trace is not None else None,
                        "e3_task_relevance_ms": float(trace.task_relevance_ms) if trace is not None else None,
                        "gripper_detection_ms": float(trace.gripper_detection_ms) if trace is not None else None,
                        "gripper_detection_valid": trace.gripper_valid if trace is not None else None,
                        "gripper_confidence": trace.gripper_confidence if trace is not None else None,
                        "gripper_protected_tokens": int(trace.gripper_protected_tokens) if trace is not None else 0,
                        "gripper_center_xy": list(trace.gripper_center_xy) if trace is not None and trace.gripper_center_xy is not None else None,
                        "official_selector_timings": getattr(cfg, "vla_cache_selector_timings", None) if trace is None else None,
                    })
''')
    replace_once(runner,
        "                    if done:\n                        task_successes += 1\n",
        "                    if done:\n                        successful = True\n                        task_successes += 1\n")
    replace_once(runner,
        '''                except Exception as e:
                    print(f"Caught exception: {e}")
                    log_file.write(f"Caught exception: {e}\\n")
                    break
''',
        '''                except Exception as e:
                    episode_error = repr(e)
                    print(f"Caught exception: {e}")
                    log_file.write(f"Caught exception: {e}\\n")
                    break
''')
    replace_once(runner,
        "            task_episodes += 1\n            total_episodes += 1\n\n            # Save a replay video of the episode\n",
        '''            task_episodes += 1
            total_episodes += 1
            # Flush detailed observations after timing, then durably append a scenario row.
            if episode_decision_rows:
                with decision_path.open("a") as f:
                    for decision_row in episode_decision_rows:
                        f.write(json.dumps(decision_row, sort_keys=True) + "\\n")
                    f.flush(); os.fsync(f.fileno())
            scenario_row = {
                "condition": condition, "task_id": int(task_id), "task_description": task_description,
                "initial_state_id": int(initial_state_id),
                "episode_status": "error" if episode_error else "complete", "error": episode_error,
                "success": bool(successful), "policy_decisions": int(policy_decisions),
                "episode_wall_seconds": float(time.perf_counter() - episode_start),
                "mean_policy_latency_ms": float(np.mean(decision_latencies_ms)) if decision_latencies_ms else None,
                "median_policy_latency_ms": float(np.median(decision_latencies_ms)) if decision_latencies_ms else None,
                "p95_policy_latency_ms": float(np.percentile(decision_latencies_ms, 95)) if decision_latencies_ms else None,
                "mean_official_reusable_tokens": float(np.mean([r["official_reusable_visual_tokens"] for r in episode_decision_rows])) if episode_decision_rows else 0.0,
                "reuse_coverage_including_full_steps": float(sum(r["official_reusable_visual_tokens"] for r in episode_decision_rows) / max(1, 256 * len(episode_decision_rows))),
                "mean_effective_kv_projection_reuse_fraction": float(np.mean([r["effective_kv_projection_reuse_fraction"] for r in episode_decision_rows])) if episode_decision_rows else 0.0,
                "actual_kv_projection_rows_omitted": int(sum(r["projection_measurements"]["kv_projection_rows_omitted_across_pruning_layers"] for r in episode_decision_rows)),
                "actual_hidden_state_rows_omitted": int(sum(r["projection_measurements"]["hidden_state_rows_omitted_across_pruning_layers"] for r in episode_decision_rows)),
                "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
            }
            with result_path.open("a") as f:
                f.write(json.dumps(scenario_row, sort_keys=True) + "\\n")
                f.flush(); os.fsync(f.fileno())
            if episode_error:
                raise RuntimeError(f"Episode failed and remains restartable: {scenario_row}")

            # Save a replay video of the episode
''')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    args = parser.parse_args()
    apply(args.source_root)
    print(f"Applied nine-scenario resumable harness to {UPSTREAM_SHA}")

if __name__ == "__main__":
    main()
