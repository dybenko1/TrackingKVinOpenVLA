# CEO-V2 F2 — Validation and Matched Timing Status

## Validated implementation

The opt-in Level 2 execution candidates are implemented in the existing Level 1/2 path. The candidate flags are off by default and affect only the matched C2 path: cached active-position/index plans, cached invariant RoPE position-index preparation, or both. No checkpoint or policy weights changed.

## CPU and static checks

- Full package regression suite: **67 passed, 0 failed** (8.57 s).
- Python compilation of the matched-prefill runner passed.
- Shell syntax validation of the four-arm runner passed.
- A narrower recheck of the two directly affected test modules also passed: 28 tests.
- Existing environment warnings: deprecated `TRANSFORMERS_CACHE`; SciPy warns that installed NumPy 2.5.2 is above its declared `<2.5` range. No dependency changes were made.

## Live CUDA parity evidence

- The five-step Level 1 live smoke passed with actual in-place K/V projection skipping; skipped-row counts per decision were 0, 5504, 5504, 5536, 5504, 288 across the six-decision check.
- Full-refresh parity is recorded in `F2/step0_parity_retry_20261209T002500Z/full_refresh_parity.json`.
- The final four-mode Level 2 smoke passed for control, index-plan only, RoPE-index cache only, and combined. Across all modes, action token IDs, decoded actions, RGB/masks, simulator state, refresh masks, source-step/token-age provenance, and final cache contents matched.
- Final retained K/V SHA-256 in each mode: `67a857ff56019998a4d92eff9fa4bbc4fd725007fd86b039b291a203f2685eae`.
- Diagnostic cache validation used full retained-cache comparisons; production-path smoke separately ran with diagnostics disabled. Cache hit/miss counts are diagnostic only and are not latency claims.

Evidence: `F2/l2_cache_parity_retry_20261209T014000Z/l2_candidate_smoke.json`, `F2/l2_candidates_production_path_20261209T012200Z/l2_candidate_smoke.json`, and `F2/step0_parity_retry_20261209T002500Z/full_refresh_parity.json`.

## Current scheduling state

The six-observation paired matched-prefill timing screen has **not started**. Fresh host checks at 2026-12-09 02:04:46–02:04:48 UTC showed 42%, 41%, and 49% GR3D utilization and RAM around 16.3/62.8 GiB. Host process inspection found another account's active OLMoE evaluation (`moeval.cli entropy`, PID 3045582) at about 86% of one CPU core; its GPU use is consistent with the telemetry. The existing OpenVLA Docker container is still running and accessible. No process was signalled or changed.

Per management protocol v1.1, this is an actual competing GPU workload, so the timing screen is waiting for GPU availability. This is not a formal reservation requirement and is not an implementation failure. Paired timing results captured during another model's GPU workload would be confounded. Recheck host/container processes and `tegrastats`; launch the frozen four-arm screen only after no competing GPU workload is visible.

## Frozen timing screen and resumption

- Input manifest: `/tmp/ceo_v2_matched_samples6.json` (six existing saved observations, tasks 4/5/7, states 0/1, step 1; exact RGB/mask hashes already paired).
- For each sample: 2 warmups + 5 timed repeats for Fresh, B3, and C2; four sequential flag modes; **552 total policy calls:** 504 matched calls (360 timed + 144 warmups; 6 × 3 modes × 7 calls × 4 configurations), plus 24 unmeasured E3 anchors and 24 prior-attention sidecar calls (one each per sample/configuration). This is a bounded screen, not 36-observation confirmation or closed-loop evaluation.
- The same E3 full-prefill anchor and saved mask are restored for each selective repeat. Selector/relevance preparation remains outside the timed interval; layer-15 attention capture is inside the B3/C2 policy call. It is not an aged-cache replay.
- Resume command, from host worktree: `docker exec -d trackb-v1-coco-object-20261126 bash /opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/experiments/level1_level2_execution_optimization/run_matched_prefill_matrix.sh`. Inject the run ID, host commit/dirty/diff hashes, container name, and immutable image ID before launch; preserve each arm directory as unique.

## Independent review and provenance gate

The independent F2 review passed the saved smoke-evidence checks and requested explicit total-call accounting plus fail-closed source provenance. The container launcher now requires a 40-hex source commit, the exact research branch, a boolean dirty flag, a 64-hex diff hash, container name, and immutable image ID before launching. It rejects clean/dirty values inconsistent with the empty/nonempty diff hash. The wait service derives commit, branch, dirty state and diff hash dynamically from the current worktree and supplies the inspected container/image identity. CPU negative checks confirmed missing provenance exits before model load and malformed commit SHA exits with status 2.

## Limits

The RoPE index cache assumes position embeddings remain immutable during one prefill; the smoke validates that use case, not arbitrary mutation safety. The six observations are for screening only. No acceleration claim, final candidate acceptance, aged-cache claim, or policy-level benefit is made here.

## Persistent wait process

A detached one-shot user service is active on the established Jetson account: `ceo-v2-matched-screen-wait.service` (host PID 3057176). It checks the competing process and requires a 60-second idle `tegrastats` sample before submitting the existing four-arm screen to the Docker container. Under v1.1, this actual-conflict check is sufficient; no formal reservation or explicit GPU lease is required absent a separate lab rule. Log: `experiments/kv_cache/experiments/level1_level2_execution_optimization/worker_logs/matched_screen_20261209T014100Z_gpu_wait.log`. Inspect with `systemctl --user status ceo-v2-matched-screen-wait.service` and `journalctl --user -fu ceo-v2-matched-screen-wait.service`; the service stops after submitting the benchmark.

The worker now runs the CPU pairing/summary stage after all four arms. It requires exactly 90 timed rows per arm, five repeats for each sample/mode, matching RGB/mask hashes across modes/configurations, and finite nonnegative timing values. It writes `paired_sample_metrics.csv`, `paired_effects.csv`, and `summary.json`; bootstrap uncertainty is clustered by the six saved sample images, with technical repeats averaged within each image. The result remains a screen only.
