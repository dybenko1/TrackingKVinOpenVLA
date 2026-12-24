# KEEP-B-01 implementation report (F1)

## Implemented change

The intervention is carried by the optional `reuse_admission_fraction` argument in `vla_cache_semantic_fgbg/integration.py::install_e3_selection_hook`. The existing V2 hook remains authoritative for semantic/gripper eligibility, task-relevance ranking, ordering and native attention-derived schedule. When the fraction is zero, `proportion_attn_var` is passed to the pinned VLA-Cache model unchanged. For KEEP-B50, the hook clones that schedule and adjusts only element 2. It computes the exact native layer-2 prefix size using the pinned fork's rule `max(1, int(p*n))`, then adds `floor(0.50*(n-native))`. This retains candidate prefix order and lets the unchanged pruning loop carry the nested set through pruning boundaries `[2,6,9,11]`.

`keep_b_01/layer2_admission.py` contains the arithmetic and device-side schedule update. The small arithmetic stays on the existing schedule device; no extra DINO pass or extra host transfer is introduced. The trace retains native schedule values for post-call metrics. `v2_gen_01/gen01_runner.py` adds the KEEP-B50 arm while retaining existing runner arm support, passes the frozen 0.50 fraction only for KEEP-B50, and writes candidate count, native/expanded layer-2 targets, native/effective schedules and existing per-layer hidden/Q/K/V row counts into per-decision records. The same runner and timers execute the contemporaneous V2 control.

## Frozen and untouched components

No changes were made to `e3_selector.py`, `e3_runtime.py`, `gripper_runtime.py`, VLA-Cache candidate ranking, the pinned Transformers fork, model/checkpoint weights, cache storage/lifecycle, attention backend, vision/projector, decoding or LIBERO environment. KEEP-A persistence ranking is not imported. B50 operates only on the already-selected V2 reusable prefix.

## Tests and review

Structural suite: 6 KEEP-B arithmetic tests plus inherited V2 selector and projection-monitor suites, **15 tests passed** in the established Jetson container. Python compilation, shell syntax and diff checks passed. The independent source review confirmed prefix arithmetic, preserved V2 ordering, nested-layer behavior, and the existing single upstream layer-2 count synchronization. The runner retains all earlier arm options and adds KEEP-B50.

Live CUDA validation then passed on the selected Spatial task 9 / initial state 13. Both V2 and B50 were replayed for two consecutive decisions with separately restored incoming caches. For both decisions, exact action and action-token parity, semantic/selector masks, task-relevance ranking, layer positions/schedules, all 32 per-layer projection row counts, outgoing K/V hashes, and previous-attention hashes passed. Bootstrap row counts matched. On the first selective decision, V2 and B50 both processed 231 rows in layers 2–5 under the emitted trace except that B50 processed 208 rows at layers 2–3, confirming 23 extra layer-2 admissions. The exact 23 added patch IDs, native target 56, B50 target 79, and layer-2 K/V projection-row change were recorded. This validates the mechanism, not closed-loop latency or success.

Runtime provenance: the active container is `trackb-v1-coco-object-20261126`, image `openvla-talk2dino-siglip:20261116`, PyTorch 2.6.0, CUDA 12.8, Orin. The runner's effective import reports Transformers 4.47.0 because the pinned Transformers source tree is first on `PYTHONPATH`; a plain installed-package probe without that source override reports 4.49.0. The runtime warning also notes the checkpoint expects Transformers 4.40.1 / tokenizers 0.19.1, while the effective process has tokenizers 0.21.0. This matches the inherited V2 runtime and is disclosed, not silently substituted. The model config is set to SDPA, while requesting attention outputs causes the pinned Llama implementation to use its manual attention fallback. Both arms share this behavior. Checkpoint loader refreshes checkpoint-side Python/config metadata and creates timestamped backups; model weight files were not changed. Runtime and checkpoint hashes are recorded separately.

The campaign can now proceed. Full suite/task episodes and same-observation references are not included in this preflight report.

## Classification and deviations

This is the expressly authorized Class C algorithmic intervention: B50 additional admission at layer 2. The only code-path deviation from baseline is the treatment's layer-2 schedule element. The normal V2 control passes zero and preserves the schedule object. Native adaptive targets are logged separately from realized row counts because cache divergence can alter later attention schedules. No deviations to the scientific settings are intended.
