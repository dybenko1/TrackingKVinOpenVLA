# CEO-V2 F0 Amendment 1 — Conditional Execution Approval

**Date:** 2026-12-08
**Approved review:** user attachment `CEO-V2 — F0 Review and Conditional Execution Approval`
**Reviewed baseline:** commit `c27ebcbcce5f0e03dc178ea364519b723391308b`
**Protocol:** `THESIS_EXPERIMENT_MANAGEMENT.md` v1.0
**Status:** F1 may proceed; GPU measurements remain gated on verified runtime provenance, structural correctness, independent preflight, and exclusive Jetson scheduling.

This amendment supersedes the F0 call-budget and runtime-duration estimates in the initial plan. It does not change the frozen scientific mechanisms. E3 Expanded Global epoch 26, S1 selection, BF16, TR20, block-24 gripper protection, BG-streak-5, and the existing C2 progressive schedule remain unchanged. Numerical-precision tuning, temporal-adaptive execution, semantic training, and general OpenVLA optimizations remain excluded.

## Corrections and execution gates

1. The screening groups contain **25 selective/reference arm-runs**, not 24. Adding one contemporary Fresh control in each of four package blocks makes 29 timed arms, up to 1,218 calls including warmups, plus 24 anchor builds. The revised workload breakdown and exact definitions are in `EXECUTION_PLAN.md`.
2. The plan now budgets up to 11,468–12,305 inference calls through T4, or 16,673–17,510 if optional T3-F full replay is needed. These are upper bounds, not duration claims. Expected policy inference for nine episodes is 15–22 minutes per arm based on historical decision counts and latency. Simulator/reset/loading/logging/orchestration wall time lacks adequate historical measurements and will be reported separately after collection.
3. T3 is split into (A) identical-aged-state selective parity and (B) independently evolving rolling-cache replay. T3-S covers approximately 20 consecutive decisions per scenario; T3-F over the full available trajectory is reserved for finalists or unresolved correctness questions.
4. T4 is limited to Contemporary Fresh, the best validated Level 1 implementation, and the best validated Level 2 implementation: 27 episodes maximum. If only one selective finalist qualifies, run 18. Additional arms need a written methodological justification.
5. F1–F4 lifecycle names and progress outputs are corrected: F1 implementation report; F2 preflight/provenance; F3 execution; F4 independent validation and publication. Validated compact artifacts may be published incrementally, with local-live and GitHub-published states distinguished.
6. Four live agent slots include Lead. Current assignment is Lead `/root`; Agent 1 `/root/targeted_level1`; Agent 2 `/root/targeted_level2`; Agent 4 `/root/ceo_v2_validator`. Agent 3 is queued and rotates in for GPU execution after implementation handoffs. GPU is always serialized under the Lead-owned queue/lease. No parallel GPU execution and no loss of independent validation.

## F1/F2 gate status at amendment

The host identifies as `ubuntu`, ARM64 Tegra, and Docker daemon access succeeds when explicitly authorized. Container `trackb-v1-coco-object-20261126` uses image `openvla-talk2dino-siglip:20261116`, has the repository mounted at `/opt/openvla`, and is running. Read-only inspection found only its long-lived `sleep infinity` process and about 6.745 GiB container memory use.

Inside that container, a CPU-only import probe with `CUDA_VISIBLE_DEVICES=""` loaded the actual modules and recorded their file paths and SHA-256. The adaptive runner loaded from `/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/experiments/adaptive_hybrid_kv_runner.py` with SHA `ac0f74fdb399911fea9766ee5669e458adef76df1ca27610ce895cea87877e0e`. It also resolved the Level 1/2, policy, and Stage 3/4 modules under the expected mounted worktree. This verifies present import resolution; it does **not** prove what prior historical processes imported.

The container worktree's `.git` file points to `/home/oscar/projects/TrackingKVinOpenVLA/openvla/cache/worktrees/trackb-talk2dino-siglip/.git/worktrees/trackb-dense-grounding-v2`, which is unavailable inside the container mount; therefore `git rev-parse` from that worktree fails. The measurement wrapper must inject the source commit from the host and record each actually imported file's hash from the running process. The in-process manifest must be captured after imports and model load for every run; if historical import provenance cannot be recovered, historical results remain labeled runtime-import-unverified and a contemporary source-faithful reference is required.

The initial read-only host snapshot showed another user's CPU-intensive `probe_aj2.py` job with a `--gpu` option. `tegrastats` sampled `GR3D_FREQ 0%` during two seconds, which did not establish exclusivity. **No GPU/model benchmark was started.** The latest process snapshot no longer shows that job, but the Lead must still obtain/confirm the existing lab's explicit exclusive scheduling window and recheck processes/telemetry immediately before model load. Do not stop, signal, reconfigure, or interfere with other work. Until exclusive access is confirmed, GPU-dependent work is `waiting_for_gpu`; safe CPU-only implementation and tests may continue.

## Amendment validation

Recalculate call totals from the arm/repetition tables in `EXECUTION_PLAN.md` before starting each package. The current totals are planning caps and are reduced when gates reject/omit arms. Any further change to scientific variables, workload caps, or comparisons requires a versioned design amendment and researcher review only if it materially changes the scientific question or correctness criteria.


## F1 CPU implementation checkpoint

On 2026-12-08, the Lead completed bounded CPU-only tests inside the validated container with `CUDA_VISIBLE_DEVICES=""`: **32 passed, 0 failed** across the Level 1 in-place cache, Level 2 hidden-state skip, and runtime-provenance tests. Python compilation, JSON parsing and `git diff --check` passed. An independent CPU-only saved-artifact preflight paired 36 identical RGB/mask observations across the nine scenarios. Source-step maps agreed on 35; the one differing map (task 7/state 2/step 48, token 98: B2 source 47 versus B3 source 46) is explicitly recorded and is not used as aged-cache parity. No model was loaded and no GPU benchmark was run. The implementation report, exact source-file hashes and local run state are under `CEO_V2/F1/` and `CEO_V2/F2/cpu_preflight/`.

The latest read-only process search no longer found `probe_aj2.py` or another user CUDA workload; the validated container is running as the only active container. Three `tegrastats` samples showed GR3D 0%. This confirms an idle snapshot only; no explicit lab exclusive slot/lease is recorded, so F2 model loading and GPU work remain gated until that scheduling condition is confirmed.

Independent review then identified provenance and artifact-overwrite risks. These were corrected before publication: provenance now requires a full host Git SHA and branch, explicit dirty state/diff SHA, and container name/image ID; it records the actual loaded `run` and policy modules, the four OpenVLA model shards and index/config, processor/tokenizer identity, and E3/CLIP/detector hashes. It captures actual cache class/layout after the first untimed fresh anchor and before timing. CEO run output requires a unique run-ID directory and refuses existing sample/runtime/latency outputs. The final **32-test** CPU suite was rerun after the corrections, and the independent reviewer signed off the F1 CPU package for incremental publication. GPU/model parity remains unvalidated.
