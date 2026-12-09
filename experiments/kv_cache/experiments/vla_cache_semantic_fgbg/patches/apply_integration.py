#!/usr/bin/env python3
"""Apply the minimal E3 selector hook to the pinned official VLA-Cache copy.

This is an idempotent, exact-anchor source overlay. It changes no policy
weights, cache implementation, task-relevance ranking, or Transformer code.
The research worktree supplies `integration.py`; the official reference tree
remains pinned separately at a4909880573868dee2769343d52e793c0341678b.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

UPSTREAM_SHA = "a4909880573868dee2769343d52e793c0341678b"


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    if new in text:
        return
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Patch anchor must occur exactly once in {path}, found {count}")
    path.write_text(text.replace(old, new, 1))


def apply(source_root: Path) -> None:
    source_root = source_root.resolve()
    upstream = source_root.parents[1]
    # Accept any safe-directory configuration without mutating global git
    # settings. This verifies the exact source parent before touching files.
    got = subprocess.check_output(
        ["git", "-c", "safe.directory=*", "-C", str(upstream), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if got != UPSTREAM_SHA:
        raise RuntimeError(f"Expected official VLA-Cache {UPSTREAM_SHA}, got {got}")

    utils = source_root / "experiments/robot/openvla_utils.py"
    robot = source_root / "experiments/robot/robot_utils.py"
    model = source_root / "prismatic/extern/hf/modeling_prismatic.py"
    if not utils.is_file() or not robot.is_file() or not model.is_file():
        raise FileNotFoundError("Expected official OpenVLA utility files were not found")

    # Upgrade an already-installed earlier V2 overlay in place. In control
    # arms the detector is absent and the config value is None, so the hook
    # must use the frozen S1 default rather than float(None).
    utils_text = utils.read_text()
    old_threshold = 'gripper_confidence_threshold=float(getattr(cfg, "gripper_confidence_threshold", 0.10108617693185806))'
    new_threshold = 'gripper_confidence_threshold=float(getattr(cfg, "gripper_confidence_threshold", None) or 0.10108617693185806)'
    if old_threshold in utils_text:
        utils.write_text(utils_text.replace(old_threshold, new_threshold))

    # The detector decides after the existing visual forward. If confidence
    # fails, convert that same observation to a true full refresh by dropping
    # the old cache immediately before the language-model call. Normal policy
    # calls do not set this one-shot flag.
    replace_once(
        model,
        """            # Dispatch to Language Model
            language_model_output = self.language_model(
""",
        """            # A low-confidence E3 gripper detection requests a full refresh.
            # The one-shot flag is set by the passive DINO hook after features are captured.
            if getattr(self, "_vla_cache_force_full_refresh", False):
                past_key_values = None
                self._vla_cache_force_full_refresh = False

            # Dispatch to Language Model
            language_model_output = self.language_model(
""",
    )

    # The V1 overlay may already be present in the persistent reference tree.
    # In that case update only the existing hook call with optional detector
    # arguments instead of trying to reapply anchors from pristine upstream.
    current_utils = utils.read_text()
    if "install_e3_selection_hook" in current_utils:
        old_call = """            allow_reuse=e3_allow_reuse,
            task_relevant_selection=task_relevant_selection,
            layer_mask_schedule=get_layer_mask_schedule,
        )"""
        new_call = """            allow_reuse=e3_allow_reuse,
            task_relevant_selection=task_relevant_selection,
            layer_mask_schedule=get_layer_mask_schedule,
            gripper_detector=getattr(cfg, "gripper_detector", None),
            gripper_confidence_threshold=float(getattr(cfg, "gripper_confidence_threshold", None) or 0.10108617693185806),
        )"""
        replace_once(utils, old_call, new_call)
        replace_once(utils,
            '    # Get action. Always remove the hook, even when policy inference raises.\n',
            '    # The pinned OpenVLA custom model uses the VLA-Cache Transformers fork Cache API.\n'
            '    # Explicitly advertise that supported cache class to GenerationMixin validation.\n'
            '    if prompt_cache is not None:\n'
            '        vla._supports_cache_class = True\n'
            '    # Get action. Always remove the hook, even when policy inference raises.\n')
        return

    replace_once(
        robot,
        """        action, last_caches, result_image = get_vla_action(
            cfg, model, processor, cfg.pretrained_checkpoint, obs, task_label, cfg.unnorm_key, center_crop=cfg.center_crop, last_caches=last_caches
        )""",
        """        action, last_caches, result_image = get_vla_action(
            cfg, model, processor, cfg.pretrained_checkpoint, obs, task_label, cfg.unnorm_key,
            center_crop=cfg.center_crop, last_caches=last_caches,
            e3_projected_queries=getattr(cfg, "e3_projected_queries", None),
            e3_enabled=bool(getattr(cfg, "e3_semantic_selector", False)),
        )""",
    )

    replace_once(
        utils,
        "def get_vla_action(cfg, vla, processor, base_vla_name, obs, task_label, unnorm_key, center_crop=False, last_caches=None):",
        "def get_vla_action(cfg, vla, processor, base_vla_name, obs, task_label, unnorm_key, center_crop=False, last_caches=None, e3_projected_queries=None, e3_enabled=False):",
    )

    replace_once(
        utils,
        """    if cfg.use_vla_cache:
        print(\">> VLA-Cache inference mode\")
        # Step 1: Identify visually stable patches across frames
        if prompt_cache is not None:
            stable_patches = find_static_patches(image, prev_image, top_k=130)

        # Step 2: Use prior attention to filter out task-relevant tokens
        if prev_attn is not None:
            result_image, remaining_static_tokens_indices = task_relevant_selection(
                prev_attn, image, stable_patches
            )

            # Step 3: Merge remaining static token indices and update model config
            mask_indices = torch.tensor(remaining_static_tokens_indices, device=DEVICE) if remaining_static_tokens_indices else None

            vla.language_model.config.reusable_patches = mask_indices
            vla.language_model.config.proportion_attn_var = get_layer_mask_schedule(prev_attn)
""",
        """    if cfg.use_vla_cache:
        print(\">> VLA-Cache inference mode\")
        if e3_enabled:
            if e3_projected_queries is None:
                raise ValueError(\"E3 selector enabled without cached projected query embeddings\")
            # The selector is installed after processor input construction, on
            # the same DINO block-24 forward that feeds the policy.
            vla.language_model.config.reusable_patches = None
            vla.language_model.config.proportion_attn_var = None
        else:
            # Original VLA-Cache visual-stability path; unchanged for V0-Cache.
            selector_timings = {"static_patch_ms": 0.0, "task_relevance_ms": 0.0}
            if prompt_cache is not None:
                selector_started = time.perf_counter()
                stable_patches = find_static_patches(image, prev_image, top_k=130)
                selector_timings["static_patch_ms"] = (time.perf_counter() - selector_started) * 1000.0
            if prev_attn is not None:
                selector_started = time.perf_counter()
                result_image, remaining_static_tokens_indices = task_relevant_selection(
                    prev_attn, image, stable_patches
                )
                selector_timings["task_relevance_ms"] = (time.perf_counter() - selector_started) * 1000.0
                mask_indices = torch.tensor(remaining_static_tokens_indices, device=DEVICE) if remaining_static_tokens_indices else None
                vla.language_model.config.reusable_patches = mask_indices
                vla.language_model.config.proportion_attn_var = get_layer_mask_schedule(prev_attn)
            cfg.vla_cache_selector_timings = selector_timings
""",
    )

    replace_once(
        utils,
        (
            "    # Get action.\n"
            "    action, last_caches = vla.predict_action(**inputs, unnorm_key=unnorm_key, do_sample=False, return_dict_in_generate=True," + " " + "\n"
            "                                                        output_attentions = True, past_key_values=prompt_cache)\n"
            "   " + "\n"
            "    result_image = np.array(result_image)\n"
        ),
        """    # Install a passive hook before the *existing* vision forward. It
    # computes the E3 background candidate set from DINO's native block-24
    # output, then delegates task filtering and layer scheduling to upstream.
    e3_handle = None
    e3_trace = None
    e3_allow_reuse = prompt_cache is not None and prev_attn is not None
    if e3_enabled:
        from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.integration import install_e3_selection_hook
        e3_handle, e3_trace = install_e3_selection_hook(
            vla, e3_projected_queries, prev_attn, image,
            allow_reuse=e3_allow_reuse,
            task_relevant_selection=task_relevant_selection,
            layer_mask_schedule=get_layer_mask_schedule,
            gripper_detector=getattr(cfg, "gripper_detector", None),
            gripper_confidence_threshold=float(getattr(cfg, "gripper_confidence_threshold", None) or 0.10108617693185806),
        )

    # Get action. Always remove the hook, even when policy inference raises.
    try:
        action, last_caches = vla.predict_action(**inputs, unnorm_key=unnorm_key, do_sample=False, return_dict_in_generate=True,
                                                  output_attentions=True, past_key_values=prompt_cache)
    finally:
        if e3_handle is not None:
            e3_handle.remove()
    if e3_enabled:
        from experiments.kv_cache.experiments.vla_cache_semantic_fgbg.integration import validate_selection_trace
        validate_selection_trace(e3_trace, allow_reuse=e3_allow_reuse)
        cfg.e3_last_trace = e3_trace
        if e3_trace.overlay is not None:
            result_image = Image.fromarray(e3_trace.overlay)

    result_image = np.array(result_image)
""",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True, help="Pinned VLA-Cache src/openvla directory")
    args = parser.parse_args()
    apply(args.source_root)
    print(f"Applied E3 selector integration to VLA-Cache {UPSTREAM_SHA}")


if __name__ == "__main__":
    main()
