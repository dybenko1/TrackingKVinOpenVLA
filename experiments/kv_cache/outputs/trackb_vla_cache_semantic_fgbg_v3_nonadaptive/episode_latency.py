"""V2-LATENCY-01 timing around the V3 uniform reuse ablation."""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import hashlib
import inspect
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
import transformers
from libero.libero import benchmark
from experiments.robot import robot_utils
from experiments.robot.libero.libero_utils import (
    get_libero_dummy_action, get_libero_env, get_libero_image, quat2axisangle,
)
from experiments.robot.openvla_utils import get_processor
from uniform_reuse import install


ARM = "V3-E3-Gripper-NonAdaptive"


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(data, f)
        f.flush()
        import os
        os.fsync(f.fileno())
    tmp.replace(path)


class Meter:
    """Read tensor shapes and enqueue four reusable events without per-layer waits."""
    def __init__(self, model):
        self.llm = model.language_model
        self.decoder = self.llm.model
        self.loop_start, self.loop_end, self.decode_start, self.decode_end = [
            torch.cuda.Event(enable_timing=True) for _ in range(4)
        ]
        self.model = model
        self.handles = []
        self.reset()
        self.original_generate = model.generate

    def reset(self):
        self.active = False
        self.calls = 0
        self.rows = defaultdict(dict)
        self.backend = None

    def install(self):
        self.handles += [
            self.llm.register_forward_pre_hook(self._llm_pre),
            self.llm.register_forward_hook(self._llm_post),
            self.decoder.norm.register_forward_pre_hook(self._norm_pre),
        ]
        for idx, layer in enumerate(self.decoder.layers):
            self.handles += [
                layer.register_forward_pre_hook(self._layer_pre(idx), with_kwargs=True),
                layer.self_attn.register_forward_hook(self._attn_post(idx), with_kwargs=True),
            ]
            for kind in ("q", "k", "v"):
                proj = getattr(layer.self_attn, f"{kind}_proj")
                self.handles.append(proj.register_forward_pre_hook(self._projection_pre(idx, kind)))

        def timed_generate(*args, **kwargs):
            result = self.original_generate(*args, **kwargs)
            if self.active and self.calls > 1:
                self.decode_end.record()
            return result
        self.model.generate = timed_generate

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.model.generate = self.original_generate

    def _llm_pre(self, module, args):
        if self.active:
            self.calls += 1

    def _llm_post(self, module, args, output):
        if self.active and self.calls == 1:
            self.decode_start.record()

    def _norm_pre(self, module, args):
        if self.active and self.calls == 1:
            self.loop_end.record()

    def _layer_pre(self, idx):
        def hook(module, args, kwargs):
            if not self.active or self.calls != 1:
                return
            if idx == 0:
                self.loop_start.record()
                attn_class = type(module.self_attn).__name__
                wants_attn = kwargs.get("output_attentions", args[4] if len(args) > 4 else False)
                configured = self.llm.config._attn_implementation
                if (configured == "sdpa" or "Sdpa" in attn_class) and wants_attn:
                    self.backend = "manual (attention output fallback)"
                else:
                    self.backend = f"{configured} via {attn_class}"
            x = args[0] if args else kwargs["hidden_states"]
            self.rows[idx]["hidden"] = int(x.shape[-2])
            if self.capture_positions:
                self.rows[idx]["cache_position"] = kwargs["cache_position"].detach().clone()
        return hook

    def _projection_pre(self, idx, kind):
        def hook(module, args):
            if self.active and self.calls == 1:
                self.rows[idx][kind] = int(args[0].shape[-2])
        return hook

    def _attn_post(self, idx):
        def hook(module, args, kwargs, result):
            if not self.active or self.calls != 1:
                return
            attn = result[1] if isinstance(result, tuple) and len(result) > 1 else None
            if isinstance(attn, torch.Tensor):
                self.rows[idx]["context"] = int(attn.shape[-1])
                return
            cache = result[2] if isinstance(result, tuple) and len(result) > 2 else None
            if hasattr(cache, "get_seq_length"):
                self.rows[idx]["context"] = int(cache.get_seq_length(idx))
            elif isinstance(cache, (tuple, list)) and cache and isinstance(cache[0], torch.Tensor):
                self.rows[idx]["context"] = int(cache[0].shape[-2])
            else:
                self.rows[idx]["context"] = self.rows[idx]["hidden"]
        return hook

    def metrics(self, before, arm):
        if self.calls != 7 or len(self.rows) != 32:
            raise RuntimeError(f"Expected 32 layers and seven action forwards, got {len(self.rows)}, {self.calls}")
        hidden, q, k, v, context = (
            [self.rows[i][kind] for i in range(32)] for kind in ("hidden", "q", "k", "v", "context")
        )
        prompt = context[0]
        decoder_loop = self.loop_start.elapsed_time(self.loop_end)
        published = float(self.decoder.total_cuda_time) - before
        if published is not None and not (0 < published < float("inf")):
            raise RuntimeError(f"Inherited timer delta unexpected: {published}, common {decoder_loop}")
        config = self.llm.config
        d = config.hidden_size
        width = config.intermediate_size
        kv_d = d * config.num_key_value_heads // config.num_attention_heads
        # Two floating point operations per MAC. Excludes norm, softmax and cache copies.
        flops = sum(2 * d * (d * (qq + hh) + kv_d * (kk + vv))
                    + 6 * hh * d * width + 4 * qq * cc * d
                    for qq, kk, vv, hh, cc in zip(q, k, v, hidden, context))
        metrics = {
            "paper_prefill_cuda_ms": published if published is not None else decoder_loop,
            "paper_prefill_timer": "inherited VLA-Cache events" if published is not None else "equivalent F0 decoder-loop hook events",
            "common_decoder_loop_cuda_ms": decoder_loop,
            "subsequent_decode_cuda_ms": self.decode_start.elapsed_time(self.decode_end),
            "llama_forwards": self.calls,
            "prefill_hidden_rows": hidden, "prefill_q_rows": q, "prefill_k_rows": k,
            "prefill_v_rows": v, "prefill_context_rows": context,
            "kv_projection_rows_computed": sum(k) + sum(v),
            "kv_projection_rows_omitted": 2 * 32 * prompt - sum(k) - sum(v),
            "kv_projection_rows_dense_denominator": 2 * 32 * prompt,
            "hidden_rows_omitted": 32 * prompt - sum(hidden),
            "active_hidden_rows": sum(hidden),
            "hidden_rows_dense_denominator": 32 * prompt,
            "prefill_estimated_flops": flops,
            "actual_attention": self.backend,
        }
        if self.capture_positions:
            metrics["validation_query_positions"] = [self.rows[i]["cache_position"].tolist() for i in range(32)]
        return metrics


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selector_state(cfg, model):
    conf = model.language_model.config
    trace = getattr(cfg, "e3_last_trace", None)
    reuse = getattr(conf, "reusable_patches", None)
    schedule = getattr(conf, "proportion_attn_var", None)
    if schedule is None:
        reuse = None
    return {
        "full_refresh_fallback": bool(getattr(trace, "full_refresh_fallback", False)),
        "selector_candidate_tokens": len(trace.background_candidates) if trace is not None else getattr(cfg, "v0_candidate_count", None),
        "reusable_visual_tokens": len(reuse) if reuse is not None else 0,
        "reusable_positions": reuse.tolist() if reuse is not None else [],
        "schedule": schedule.tolist() if schedule is not None else None,
        "semantic_fg_positions": np.flatnonzero(trace.foreground).tolist() if trace is not None else None,
        "gripper_protected_positions": np.flatnonzero(trace.gripper_mask).tolist() if trace is not None else None,
        "gripper_detection_valid": trace.gripper_valid if trace is not None else None,
    }


def cache_state(state):
    if state is None:
        return {}
    tensors = []
    for k, v in state["past_key_values"]:
        for tensor in (k, v):
            tensors.append(hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest())
    attentions = [
        hashlib.sha256(x.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()
        for x in state["attentions"] if isinstance(x, torch.Tensor)
    ]
    return {"kv": tensors, "attentions": attentions}



def require_all(check, flags):
    if not all(flags.values()):
        raise RuntimeError(f"{check} failed: {flags}")


def verify_uniform(metrics, selector, cache=None):
    reused = len(selector["reusable_positions"])
    context = metrics["prefill_context_rows"][0]
    observed = (metrics["prefill_hidden_rows"], metrics["prefill_q_rows"],
                metrics["prefill_k_rows"], metrics["prefill_v_rows"])
    checks = {
        "has_eligible_reuse": reused > 0,
        "constant_unit_schedule": selector["schedule"] == [1.0] * 32,
        "all_32_layers_omit_eligible": all(rows == [context - reused] * 32 for rows in observed),
        "full_attention_context": metrics["prefill_context_rows"] == [context] * 32,
        "actual_omitted_rows": metrics["kv_projection_rows_omitted"] == 2 * 32 * reused,
    }
    if cache is not None:
        checks["outgoing_cache_full_context"] = all(k.shape[-2] == v.shape[-2] == context
                                                     for k, v in cache["past_key_values"])
    require_all("uniform reuse", checks)


def verify_cache_positions(state, incoming, reused):
    current = list(state["past_key_values"])
    previous = list(incoming["past_key_values"])
    if len(current) != len(previous) or len(current) != 32:
        raise RuntimeError("Expected all 32 cache layers")
    retained = []
    updated = []
    for (new_k, new_v), (old_k, old_v) in zip(current, previous):
        ids = torch.tensor(reused, device=new_k.device, dtype=torch.long)
        fresh_ids = torch.tensor(sorted(set(range(new_k.shape[-2])) - set(reused)),
                                 device=new_k.device, dtype=torch.long)
        retained.append(all(torch.equal(a.index_select(-2, ids), b.index_select(-2, ids))
                            for a, b in ((new_k, old_k), (new_v, old_v))))
        updated.append(any(not torch.equal(a.index_select(-2, fresh_ids), b.index_select(-2, fresh_ids))
                           for a, b in ((new_k, old_k), (new_v, old_v))))
    if not all(retained) or not all(updated):
        raise RuntimeError(f"Unexpected in-place cache behavior: retained={retained}, updated={updated}")
    return {"reused_kv_bitwise_retained_each_layer": retained, "at_least_one_fresh_row_updated_each_layer": updated}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=[ARM])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenarios", nargs="+", required=True)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    cfg = SimpleNamespace(model_family="openvla", pretrained_checkpoint=args.checkpoint,
                          load_in_4bit=False, load_in_8bit=False, center_crop=True,
                          use_vla_cache=True, unnorm_key="libero_spatial",
                          e3_semantic_selector=True)
    robot_utils.set_seed_everywhere(7)
    model = robot_utils.get_model(cfg)
    processor = get_processor(cfg)
    if cfg.unnorm_key not in model.norm_stats and f"{cfg.unnorm_key}_no_noops" in model.norm_stats:
        cfg.unnorm_key += "_no_noops"
    if cfg.e3_semantic_selector:
        from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.e3_runtime import (
            load_e3_runtime, projected_queries_for_task,
        )
        from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.gripper_runtime import load_gripper_detector
        cfg.e3_runtime = load_e3_runtime(model)
        cfg.gripper_detector, detector_manifest = load_gripper_detector()
        cfg.gripper_confidence_threshold = float(detector_manifest["confidence_threshold"])

    undo = install(model)
    source = {
        name: inspect.getfile(obj) for name, obj in {
            "policy_get_action": robot_utils.get_action, "model": type(model),
            "processor": type(processor), "decoder": type(model.language_model.model),
            "attention": type(model.language_model.model.layers[0].self_attn),
            "uniform_schedule_install": install, "episode_runner": main,
        }.items()
    }
    atomic_json(args.output / "runtime" / f"{args.arm}.json", {
        "condition": args.arm, "checkpoint": args.checkpoint, "torch": torch.__version__,
        "transformers": transformers.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "source_files": source,
        "source_sha256": {name: digest(path) for name, path in source.items()},
        "configured_attention": model.language_model.config._attn_implementation,
        "model_dtype": str(next(model.parameters()).dtype),
        "pruning_locations": list(model.language_model.model.pruning_loc),
        "e3_checkpoint_sha256": cfg.e3_runtime["checkpoint_sha256"],
        "gripper_checkpoint_sha256": detector_manifest["checkpoint_sha256"],
        "gripper_confidence_threshold": cfg.gripper_confidence_threshold,
        "checkpoint_config_sha256": digest(Path(args.checkpoint) / "config.json"),
        "episode_runner_sha256": digest(__file__),
    })
    meter = Meter(model)
    meter.capture_positions = args.validate
    meter.install()
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    for scenario in args.scenarios:
        task_id, state_id = map(int, scenario.split(":"))
        target = args.output / "episodes" / args.arm / f"{task_id}_{state_id}.json"
        if target.exists() and not args.validate:
            continue
        robot_utils.set_seed_everywhere(7)
        env, task = get_libero_env(suite.get_task(task_id), cfg.model_family, resolution=256)
        try:
            env.reset()
            observation = env.set_init_state(suite.get_task_init_states(task_id)[state_id])
            for _ in range(10):
                observation, _, _, _ = env.step(get_libero_dummy_action(cfg.model_family))
            if cfg.e3_semantic_selector:
                cfg.e3_projected_queries = projected_queries_for_task(task, cfg.e3_runtime)
            size = robot_utils.get_image_resize_size(cfg)
            prev_image = cache = None
            rows = []
            success = False

            def invoke(obs, state):
                return robot_utils.get_action(cfg, model, obs, task, processor=processor, last_caches=state)[:2]

            episode_start = time.perf_counter()
            for step in range(220):
                freq_at = time.perf_counter()
                image = get_libero_image(observation, size)
                obs = {
                    "full_image": image, "prev_image": image if prev_image is None else prev_image,
                    "state": np.concatenate((observation["robot0_eef_pos"],
                            quat2axisangle(observation["robot0_eef_quat"]), observation["robot0_gripper_qpos"])),
                }
                had_cache = cache is not None
                cfg.v0_candidate_count = None
                meter.reset()
                before = float(getattr(meter.decoder, "total_cuda_time", 0.0))
                incoming_copy = copy.deepcopy(cache) if args.validate and step <= 1 else None
                meter.active = True
                torch.cuda.synchronize()
                started = time.perf_counter()
                action, cache = invoke(obs, cache)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter() - started) * 1000
                meter.active = False
                if args.validate and step <= 1:
                    metrics = meter.metrics(before, args.arm)
                    sel = selector_state(cfg, model)
                    trace = cfg.e3_last_trace
                    observed = cache_state(cache)
                    if step == 0:
                        undo()
                        reference_action, reference_cache = invoke(obs, None)
                        fresh = {
                            "action_equal_to_v2": np.array_equal(reference_action, action),
                            "selector_equal_to_v2": selector_state(cfg, model) == sel,
                            "outgoing_cache_and_attention_equal_to_v2": cache_state(reference_cache) == observed,
                            "zero_omitted_rows": metrics["kv_projection_rows_omitted"] == 0,
                        }
                        require_all("full-refresh parity", fresh)
                        undo = install(model)
                    else:
                        verify_uniform(metrics, sel, cache)
                        retained = verify_cache_positions(cache, incoming_copy, sel["reusable_positions"])
                        query_positions = metrics.pop("validation_query_positions")
                        expected = sorted(set(range(metrics["prefill_context_rows"][0])) -
                                          set(sel["reusable_positions"]))
                        positions = {"all_32_absolute_query_positions": query_positions == [expected] * 32}
                        require_all("absolute positions", positions)
                        meter.remove()
                        unmeasured_action, unmeasured_cache = invoke(obs, copy.deepcopy(incoming_copy))
                        parity = {
                            "action": np.array_equal(unmeasured_action, action),
                            "selector": selector_state(cfg, model) == sel,
                            "outgoing_cache_and_attention": cache_state(unmeasured_cache) == observed,
                        }
                        require_all("instrumentation parity", parity)
                        undo()
                        invoke(obs, copy.deepcopy(incoming_copy))
                        reference = cfg.e3_last_trace
                        reference_sel = selector_state(cfg, model)
                        candidate_parity = {
                            "fg": np.array_equal(trace.foreground, reference.foreground),
                            "gripper": np.array_equal(trace.gripper_mask, reference.gripper_mask),
                            "confident_gripper": trace.gripper_valid is True and reference.gripper_valid is True,
                            "gripper_coordinates": trace.gripper_center_xy == reference.gripper_center_xy,
                            "gripper_confidence": trace.gripper_confidence == reference.gripper_confidence,
                            "eligible_reuse": sel["reusable_positions"] == reference_sel["reusable_positions"],
                        }
                        require_all("selector parity with V2", candidate_parity)
                        cutoff = cfg.gripper_confidence_threshold
                        cfg.gripper_confidence_threshold = float("inf")
                        try:
                            fallback_v2, fallback_v2_cache = invoke(obs, copy.deepcopy(incoming_copy))
                            fallback_v2_selector = selector_state(cfg, model)
                            undo = install(model)
                            fallback_v3, fallback_v3_cache = invoke(obs, copy.deepcopy(incoming_copy))
                            fallback_v3_selector = selector_state(cfg, model)
                        finally:
                            cfg.gripper_confidence_threshold = cutoff
                        fallback = {
                            "fallback_triggered": fallback_v3_selector["full_refresh_fallback"] is True,
                            "no_reuse": not fallback_v3_selector["reusable_positions"],
                            "selector_equal_to_v2": fallback_v3_selector == fallback_v2_selector,
                            "action_equal_to_v2": np.array_equal(fallback_v2, fallback_v3),
                            "outgoing_cache_and_attention_equal_to_v2":
                                cache_state(fallback_v3_cache) == cache_state(fallback_v2_cache),
                        }
                        require_all("invalid detector fallback", fallback)
                        atomic_json(args.output / "validation" / f"{args.arm}.json", {
                            "condition": args.arm, "scenario": scenario, "decision": 2,
                            "fresh": fresh, "parity": parity, "selector_v2_parity": candidate_parity,
                            "fallback": fallback, "position_checks": positions, "retained_cache": retained,
                            "v2_selector": reference_sel, "v3_selector": sel, "metrics": metrics,
                        })
                        return
                action_sim = robot_utils.normalize_gripper_action(action.copy(), binarize=True)
                action_sim = robot_utils.invert_gripper_action(action_sim)
                ready_seconds = time.perf_counter() - freq_at
                observation, _, done, _ = env.step(action_sim.tolist())
                after_env_step = time.perf_counter()
                ctrl_s = after_env_step - freq_at
                metrics = meter.metrics(before, args.arm)
                sel = selector_state(cfg, model)
                if sel["reusable_positions"]:
                    verify_uniform(metrics, sel)
                elif metrics["kv_projection_rows_omitted"] != 0:
                    raise RuntimeError("K/V rows omitted on an unpruned decision")
                row = {
                    "policy_decision": step, "policy_latency_ms": elapsed,
                    "control_cycle_seconds": ctrl_s,
                    "observation_to_action_seconds": ready_seconds,
                    "full_refresh_decision": not had_cache or metrics["kv_projection_rows_omitted"] == 0,
                    **metrics, **sel,
                }
                rows.append(row)
                prev_image = image
                if done:
                    success = True
                    break
            secs = after_env_step - episode_start
            atomic_json(target, {
                "condition": args.arm, "task_id": task_id, "initial_state_id": state_id,
                "success": success, "episode_status": "complete", "policy_decisions": len(rows),
                "episode_wall_seconds": secs, "control_hz": len(rows) / secs,
                "paper_action_hz": len(rows) / sum(r["observation_to_action_seconds"] for r in rows),
                "configured_attention": model.language_model.config._attn_implementation,
                "actual_attention": rows[0]["actual_attention"], "decisions": rows,
            })
            print(f"Completed {args.arm} {scenario}: {success}, {len(rows)} decisions", flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
