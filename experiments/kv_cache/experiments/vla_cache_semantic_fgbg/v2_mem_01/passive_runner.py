"""Low overhead observation-to-action metrics for the three frozen policy arms."""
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
        prompt = hidden[0]
        decoder_loop = self.loop_start.elapsed_time(self.loop_end)
        published = float(self.decoder.total_cuda_time) - before if arm != "F0-Original" else None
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
        return {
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=["F0-Original", "V0-Cache", "V2-E3-Gripper"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenarios", nargs="+", required=True)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--mem-instrument", action="store_true")
    args = parser.parse_args()
    cache_arm = args.arm != "F0-Original"
    cfg = SimpleNamespace(model_family="openvla", pretrained_checkpoint=args.checkpoint,
                          load_in_4bit=False, load_in_8bit=False, center_crop=True,
                          use_vla_cache=cache_arm, unnorm_key="libero_spatial",
                          e3_semantic_selector=args.arm == "V2-E3-Gripper")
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

    source = {
        name: inspect.getfile(obj) for name, obj in {
            "policy_get_action": robot_utils.get_action, "model": type(model),
            "processor": type(processor), "decoder": type(model.language_model.model),
            "attention": type(model.language_model.model.layers[0].self_attn),
        }.items()
    }
    atomic_json(args.output / "runtime" / f"{args.arm}.json", {
        "condition": args.arm, "checkpoint": args.checkpoint, "torch": torch.__version__,
        "transformers": transformers.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "source_files": source,
        "source_sha256": {name: digest(path) for name, path in source.items()},
        "configured_attention": model.language_model.config._attn_implementation,
        "model_dtype": str(next(model.parameters()).dtype),
    })
    meter = Meter(model)
    meter.install()
    observer = None
    if args.mem_instrument:
        from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.v2_mem_01.passive_observer import PassiveObserver
        observer = PassiveObserver(model)
        observer.install()
    if args.arm == "V0-Cache":
        from experiments.robot import openvla_utils
        original = openvla_utils.find_static_patches

        def counted_static(*a, **kw):
            result = original(*a, **kw)
            cfg.v0_candidate_count = len(result)
            return result
        openvla_utils.find_static_patches = counted_static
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
            if observer is not None:
                observer.source_step.fill(-1)
                observer.last_features = None
            memory_rows = []
            success = False

            def invoke(obs, state):
                if cache_arm:
                    return robot_utils.get_action(cfg, model, obs, task, processor=processor, last_caches=state)[:2]
                return robot_utils.get_action(cfg, model, obs, task, processor=processor), None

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
                if observer is not None:
                    observer.begin()
                before = float(getattr(meter.decoder, "total_cuda_time", 0.0))
                incoming_copy = copy.deepcopy(cache) if args.validate and step in (0, 1) else None
                torch_rng = torch.random.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state_all()
                np_rng = np.random.get_state()
                meter.active = True
                torch.cuda.synchronize()
                started = time.perf_counter()
                action, cache = invoke(obs, cache)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter() - started) * 1000
                meter.active = False
                mem = observer.finish(step, getattr(cfg, "e3_last_trace", None)) if observer is not None else None
                if args.validate and step in (0, 1):
                    metrics = meter.metrics(before, args.arm)
                    sel = selector_state(cfg, model)
                    observed = cache_state(cache)
                    layer_rows_match = list(map(int, mem["layer_hidden_rows"])) == metrics["prefill_hidden_rows"]
                    if not layer_rows_match:
                        raise RuntimeError("Observed absolute-position row counts differ from decoder meter")
                    if observer is not None:
                        observer.active = False
                    meter.remove()
                    reference_action, reference_cache = invoke(obs, incoming_copy)
                    torch.random.set_rng_state(torch_rng)
                    torch.cuda.set_rng_state_all(cuda_rng)
                    np.random.set_state(np_rng)
                    parity = {
                        "action": np.array_equal(reference_action, action),
                        "selector": selector_state(cfg, model) == sel,
                        "outgoing_cache_and_attention": cache_state(reference_cache) == observed,
                        "layer_position_rows_match_projection_rows": layer_rows_match,
                    }
                    if observer is not None:
                        # Hooks remain installed but are inert; re-enable the observer for the next step.
                        observer.active = False
                    if not all(parity.values()):
                        raise RuntimeError(f"Instrumentation changed behavior: {parity}")
                    validation_path = args.output / "validation" / f"{args.arm}.json"
                    prior = json.loads(validation_path.read_text()) if validation_path.exists() else {"decisions": []}
                    prior.setdefault("decisions", [])
                    prior["decisions"] = [d for d in prior["decisions"] if int(d.get("decision", -1)) != step]
                    import hashlib
                    prior["decisions"].append({"decision": step, "parity": parity, "metrics": metrics,
                        "memory_capture": {"feature_shape": list(mem["features"].shape),
                            "feature_sha256": hashlib.sha256(mem["features"].tobytes()).hexdigest(),
                            "layer_hidden_rows": mem["layer_hidden_rows"].tolist(),
                            "visual_patches_processed_by_layer": mem["processed_by_layer"].sum(axis=1).tolist(),
                            "semantic_fg_count": int(mem["foreground"].sum()),
                            "gripper_count": int(mem["gripper"].sum()),
                            "task_relevant_bg_count": int(mem["task_relevant_background"].sum()),
                            "selector_reusable_count": int(mem["selector_reusable"].sum())}})
                    prior.update({"condition": args.arm, "scenario": scenario,
                                  "independent_incoming_cache_copies": True,
                                  "instrumented_vs_uninstrumented": True})
                    atomic_json(validation_path, prior)
                    meter.install()
                    if step == 1:
                        if len(prior["decisions"]) != 2 or not all(
                            all(d["parity"].values()) for d in prior["decisions"]
                        ):
                            raise RuntimeError("Two-step instrumented/uninstrumented parity gate failed")
                        return
                action_sim = robot_utils.normalize_gripper_action(action.copy(), binarize=True)
                action_sim = robot_utils.invert_gripper_action(action_sim)
                ready_seconds = time.perf_counter() - freq_at
                observation, _, done, _ = env.step(action_sim.tolist())
                after_env_step = time.perf_counter()
                ctrl_s = after_env_step - freq_at
                metrics = meter.metrics(before, args.arm)
                sel = selector_state(cfg, model)
                row = {
                    "policy_decision": step, "policy_latency_ms": elapsed,
                    "control_cycle_seconds": ctrl_s,
                    "observation_to_action_seconds": ready_seconds,
                    "full_refresh_decision": not had_cache or metrics["kv_projection_rows_omitted"] == 0,
                    **metrics, **sel,
                }
                if mem is not None:
                    mem_dir = args.output / "memory" / args.arm / f"{task_id}_{state_id}"
                    mem_dir.mkdir(parents=True, exist_ok=True)
                    tmp = mem_dir / f"{step:04d}.npz.tmp"
                    with tmp.open("wb") as stream:
                        np.savez_compressed(stream, **mem)
                        stream.flush()
                        import os
                        os.fsync(stream.fileno())
                    tmp.replace(mem_dir / f"{step:04d}.npz")
                    row["memory_artifact"] = str((mem_dir / f"{step:04d}.npz").relative_to(args.output))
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
    if observer is not None:
        observer.close()


if __name__ == "__main__":
    main()
