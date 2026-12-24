# KEEP-B-01 execution plan

Protocol applied: `THESIS_EXPERIMENT_MANAGEMENT.md` v1.1. Branch parent is V2/MEM-03 commit `6f4465c52a9c30d0ddd2fcdc1c17a098d41fc73`, not KEEP-A.

## Reused and modified code

- Reuse `experiments/kv_cache/experiments/vla_cache_semantic_fgbg/integration.py` (`install_e3_selection_hook`, `validate_selection_trace`, `ProjectionRowMonitor`) for the existing DINO capture, V2 selection, patch-to-language-position mapping, and projection row observation. Add the optional B50 schedule adjustment and detailed native/realized trace here.
- Reuse `e3_selector.py`, `e3_runtime.py`, and `gripper_runtime.py` unchanged for E3 scoring, CLIP query caching, and frozen gripper detection.
- Reuse `patches/apply_runner_patch.py` and `patches/apply_integration.py` as the exact pinned VLA-Cache overlay route. Modify only the research-owned integration hook, not the upstream candidate selector or cache/layer implementation.
- Reuse `v2_gen_01/gen01_runner.py`, scenario manifest, runtime manifest, and reporting utilities for task definitions, environment setup, scenario identity and restart patterns. Reuse the policy invocation path and instrumentation patterns from `run_v2_gripper_pipeline.py`.
- Add KEEP-B-specific schedule/unit tests, B0/B50 integration validation, runner, result aggregation and report generation under `experiments/kv_cache/experiments/vla_cache_semantic_fgbg/keep_b_01/`.
- The pinned transformer fork remains at `2302fce58afa3a4f8461625b1394f9e9c8a7f1ea`; its `LlamaModel.forward` pruning boundaries are `[2, 6, 9, 11]`. No fork source modification is planned unless validation proves the config-schedule override cannot express the required nested prefix. Any such deviation requires review before episodes.

## Work ownership and dependencies

Codex Lead owns integration, F0–F4, launch/recovery, publication. Implementation workstream owns only the KEEP-B module/tests/runner. Independent validator reviews code and B0/B50 evidence without owning implementation. Analysis/report work can inspect inherited manifests/reports and develop CPU aggregation in parallel; it cannot run GPU work. GPU model loading, smoke, reference calls, and closed-loop episodes are serial. In this session two agents performed read-only source/evidence audits; they did not implement or run GPU workloads. Independent validation is assigned after the patch is ready.

## Planned commands and calls

From the repository root, in the pinned container environment:

1. Structural: `python -m unittest experiments.kv_cache.experiments.vla_cache_semantic_fgbg.keep_b_01.test_keep_b_selection` (CPU; synthetic cases).
2. Runtime provenance + exact B0/B50 mechanism smoke: `python -m experiments.kv_cache.experiments.vla_cache_semantic_fgbg.keep_b_01.validate_runtime --arm both --consecutive 2` (one model bootstrap per arm, at least two decisions per arm, plus a same-input B0 reference). No episode outcomes count toward the 72.
3. Reliability diagnostic: same-observation independent fresh references at up to 3 prespecified decision indices × 36 scenarios × 2 arms, bounded to 216 reference calls, outside production timing. If a selected index does not exist because an episode terminates early, record unavailable and do not replace post hoc.
4. Closed-loop: exactly 72 episodes. Run scenario pairs in balanced order and resume only incomplete scenario-arm keys. Each arm keeps its own reset state and evolving cache.
5. CPU analysis/report: scenario-paired statistics, per-layer counters, K/V and action reliability, figures, artifact hashes.
6. Git commit/push and `git ls-remote` verification.

The CPU test call count is 1 test suite. The live smoke is 2 arm boots × 2 decisions plus a B0 matched reference. The bounded reliability budget is 216 extra full-refresh calls maximum. Closed-loop budget is 72 episodes, no other treatment or historical reruns. Total planned policy calls in episodes are outcome-dependent and recorded per episode; diagnostic/smoke calls are reported separately.

## Preflight, timing, and recovery

Before GPU launch, record the actual container, imported source paths/hashes, pinned fork SHA, model checkpoint revisions, E3 and gripper hashes, effective config, manifest hash, loaded adapter class, attention backend, and current GPU/process telemetry. The observed Jetson container is `trackb-v1-coco-object-20261126` (image `openvla-talk2dino-siglip:20261116`, PyTorch 2.6.0, Transformers 4.49.0). Initial process check showed the container up and low CPU use; recheck `docker ps`, container processes, GPU memory, and `tegrastats` immediately before launch. Do not kill other work.

Production latency uses synchronized wall-clock boundaries from the inherited V2 runner for the complete policy call and paper-compatible Llama prefill timer. The two arms use identical timing code and exclude independent full-refresh references and detailed profiler runs. Report pooled decisions and scenario-weighted paired differences with task-cluster bootstrap intervals. Keep selector, vision/projector, decoder, full-refresh/selective subsets separate. Never infer acceleration from row counts.

Persist each complete episode before advancing. Resume only keys absent from the durable ledger after verifying run fingerprint and scenario identity. On interruption, leave partial episode files non-valid and rerun that arm/scenario from its original initial state. A changed code/config/checkpoint fingerprint invalidates affected runs. Reporting-only repairs retain valid episodes.

## Feedback checkpoints

F0 is this plan and design. F1 records exact file/function diffs, tests, agent work and deviations. F2 records provenance, resources, manifest hashes, commands and each validation gate before closed-loop. F3 persists `RUN_STATUS.json` and append-only `RUN_HISTORY.jsonl` on every stage/episode. F4 reports all metrics, uncertainty, failed gates and verified publication. Status is written locally during execution and published only as an explicitly timestamped snapshot.
