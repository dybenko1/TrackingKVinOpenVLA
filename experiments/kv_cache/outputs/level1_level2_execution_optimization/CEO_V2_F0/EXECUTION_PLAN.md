# CEO-V2 F0 — Technical Execution Plan

F0 was reviewed and conditionally approved by the researcher; F1 is complete and F2 is starting under management protocol v1.1. Commands below remain proposals unless explicitly recorded in the run history. Paths are relative to the isolated `trackb-dense-grounding-v2` worktree. Use the existing validated container and Jetson; GPU commands must be serialized.

## 0. Provenance and harness gate — CEO‑V2.0

**Reuse:** `experiments/kv_cache/experiments/adaptive_hybrid_kv_runner.py` (`AdaptiveRollingKVSkip`, `attention_scores_from_assembled`, `run_episode`); `e3_global_hybrid_r5/e3_bg_streak5.py`; `level1_level2_execution_optimization/run_level1_live.py` (`install_runtime`, `load_models`, `fixed_mask_preflight`); `run_level2_hidden_state.py` (`patch_hidden_runtime`, `prep_runtime`); existing `artifact_manifest.json`, run configuration and status files.

**Plan:** (1) reconcile the current `ac0f…` file and historical `bdf4665d…` file against each output’s recorded source revision; (2) inspect container image/digest, mounted source path, Python import path, `sys.modules` origin and loaded file SHA for B2/B3 and matched benchmark; (3) tie checkpoint, tokenizer/processor, config, CUDA/PyTorch/Transformers/SDPA backend and GPU model to each result; (4) recover actual imported files from run metadata/logs if possible; if impossible, mark legacy runs provenance-limited and build a new source-faithful baseline. Do not edit the existing adaptive runner to “fix” history.

**Proposed commands after approval:**

```bash
cd /opt/openvla/cache/worktrees/trackb-dense-grounding-v2
B2B3_MATCHED_OUT=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/level1_level2_execution_optimization/CEO_V2/F2/preflight-run-unique-id python -m experiments.kv_cache.experiments.level1_level2_execution_optimization.matched_b2_b3_benchmark --preflight-only
python -m experiments.kv_cache.experiments.level1_level2_execution_optimization.run_level1_live --help
python -m experiments.kv_cache.experiments.level1_level2_execution_optimization.run_level2_hidden_state --help
```

The preflight is read-only only if code review confirms its behavior. Before running, record command/source hash and inspect flags. Authorized elevated read-only Docker access on the Jetson host is available; Docker context is `default`, and the validated container/image/mounts/process table have been inspected. Tmux socket access still returns `Operation not permitted`. Historical PIDs `61169, 61260, 61247, 58006, 64533` are absent; a separate host process `probe_aj2.py` advertises `--gpu`, so GPU exclusivity is not established. Do not infer idleness from a short 0%-GR3D sample.

## 1. Shared execution cleanup — CEO‑V2.1

**Likely files:** `experiments/kv_cache/experiments/level1_level2_execution_optimization/fast_inference.py` (`fast_policy_call_with_ids`, prefill/cache clone and timing); `inplace_kv_cache.py` (`InPlaceRollingKVCache` transactions); `run_level1_live.py`; `run_level2_hidden_state.py`; focused tests under the package’s existing test directory (locate with `rg --files`).

Create a one-change-per-run branch/worktree for: `PLAN` immutable validated per-decision write-plan; `AUDIT` remove redundant diagnostic tensor audits from timed production path while retaining equivalent out-of-timer validation; `POS` remove duplicate C2 layerwise position readbacks only after confirming positions are invariant/available; `COMBINED` apply only individually accepted changes. Add a typed immutable plan with source/destination indices, layer/shape/dtype/transaction ID; validate once before mutation; ensure commit/rollback and fail-closed semantics. Audit removal cannot remove a correctness guard unless an equivalent boundary guard remains.

**Validation:** injected duplicate/missing/out-of-range indices, shape mismatch, stale transaction, exception during write, and rollback; exact source K/V and cache provenance before/after; decision-to-decision parity; CPU unit tests first, then one actual model smoke. No timing arm is launched until structural and behavior parity passes.

## 2. Level 1 storage — CEO‑V2.2

**Reuse:** `inplace_kv_cache.py`, `fast_inference.py`, `matched_b2_b3_benchmark.py` (`select_pairs`, per-image fresh anchor outside timed interval, `--per-scenario`, `--repeats`, `--seed`, `--arms`); `run_level1_live.py` for integration/episode metrics.

**Isolated arms:** (a) B2 COW + shallow snapshot with explicit immutable ownership and alias checks; (b) B2 without redundant bootstrap snapshots; (c) retained-only staging only if CPU/CUDA traces show full-source copy is a cost and mutation is proven isolated; (d) optimized B3 in-place transaction; (e) combine accepted storage cleanups. Compare optimized COW/IP on identical observations, masks, prefill anchor, cache source and call order. Do not change the complete source-copy behavior at the same time as the first shallow-snapshot test.

**Test and benchmark proposal:** package unit tests and failure injection; live 5-decision smoke; then matched manager-only call:

```bash
B2B3_MATCHED_OUT=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/level1_level2_execution_optimization/CEO_V2/F2/preflight-run-unique-id python -m experiments.kv_cache.experiments.level1_level2_execution_optimization.matched_b2_b3_benchmark --preflight-only
# For the later measured process, host must first inject source commit, dirty-state and delta SHA; use a NEW output directory whose basename equals run ID.
CEO_V2_RUN_ID=ceo20-unique-run-id
export B2B3_MATCHED_OUT="/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/level1_level2_execution_optimization/CEO_V2/F2/$CEO_V2_RUN_ID"
export CEO_V2_SOURCE_COMMIT="<host-verified-commit>"
export CEO_V2_SOURCE_BRANCH="thesis/trackb-dense-grounding-v2"
export CEO_V2_SOURCE_DIRTY="true"
export CEO_V2_SOURCE_DIFF_SHA256="<host-computed-64-hex-sha256>"
export CEO_V2_CONTAINER_NAME="trackb-v1-coco-object-20261126"
export CEO_V2_CONTAINER_IMAGE_ID="<host-verified-immutable-image-id>"
python -m experiments.kv_cache.experiments.level1_level2_execution_optimization.matched_b2_b3_benchmark --per-scenario 4 --repeats 5 --seed 20261208 --arms Fresh,B2,B3 --ceo-v2-run-id "$CEO_V2_RUN_ID"
```

Screen with six observations (two each across tasks 4/5/7, balanced state IDs); confirm accepted arms on four observations per each of nine task/state scenarios (36 unique observations) × five timed repetitions. Existing script default is four pairs/scenario, five repeats, seed `20261208`; freeze its selected observation keys and randomization order into run manifest. Build one identical full-prefill anchor per image outside the timer, as existing code documents. Separately time cache construction/transaction when that is the treatment—do not hide it outside end-to-end policy metrics. Rebuild the anchor for each independent repeat; never carry an aged cache into this matched-anchor benchmark.

## 3. Level 2 execution plan — CEO‑V2.3

**Reuse:** `hidden_state_skip.py` (`HiddenStateSkipContext`, `NestedHiddenStateSchedule`, `make_rectangular_causal_mask`, prune/schedule path); `run_level2_hidden_state.py` (`make_schedule_factory`, `patch_hidden_runtime`, `prep_runtime`, `run_smoke`, `run_full`, `scenario_metrics`); `matched_prefill_profile.py` and `matched_b2_b3_benchmark.py` as model-loading, timing and provenance patterns.

**Isolated arms:** `INDEX` cached five-stage index/remapping plans; `MASK` memoized identical rectangular attention masks with shape/device/dtype/content-key verification; `ROPE` reuse invariant position/RoPE preparation without changing cache positions; `GATHER` remove only duplicate late-layer hidden gathers confirmed by tensor-use audit; `COMBINED` accepted changes. Benchmark C2 against the corresponding full hidden-state path using same Level 1 storage and exact same inputs. Preserve cumulative removals after zero-based blocks 2, 6, 9, 11 (25%, 50%, 75%, 100% eligible candidates) and full K/V context. Confirm absolute causal mask and SDPA outputs, positions, Q computation, K/V rows and every layer shape. No attention or policy algorithm changes.

**Tests:** boundary lengths and variable prompt lengths, batch=1, visual/text boundary, cache positions, position encoding, mask cache invalidation, SDPA parity, and gradients disabled inference. Use bounded six-observation screen, then 36-observation confirmation for accepted changes; full 9 episodes only for finalists.

## 4. Selector execution — CEO‑V2.4

**Reuse:** E3 selector and attention semantics in `e3_global_hybrid_r5/e3_bg_streak5.py` and `adaptive_hybrid_kv_runner.py`; `run_level2_hidden_state.py`’s manager factory and previous-decision relevance provider; E3 score/mask artifact writer. Keep selector output bit-exact: same V2/semantic scores, gripper mask, ranking over eligible semantic background, tie-breaking, TR20%, and attention from previous-decision assembled layer-15 Q/K. The proposed changes are execution-only: share the exact visual feature preparation across policy/selector, batch/consolidate device reads for semantic and gripper signals, and defer attention score materialization until next decision’s selection needs it. No recomputation from skipped K, no Fresh attention, and no same-step feedback.

**Missing control:** execute bounded B2/B3 attention capture ON/OFF on matched inputs, with cache/mask fixed. The historic manager-only comparison disabled capture in both arms, and prior capture timings were non-additive. On six fixed observations, perform balanced paired capture-off/on order; separate relevance computation, score materialization, CPU transfer, and synchronization timing. Add 36-observation confirmation only if an execution change qualifies. Compare same captured scores/masks exactly, and maintain previous-decision source index.

## 5. Factorial and policy validation — CEO‑V2.5

Common storage API with explicit mode-specific failure/ownership semantics. Factorial arms: `L1-COW` full hidden, `L1-IP` full hidden, `L2-COW` progressive, `L2-IP` progressive. Include contemporary B0 Fresh and source-faithful B2/B3/C2 references where comparable. Run all arms on identical frozen observation sets with balanced Latin-square/randomized order, same model load when safe, full cleanup/synchronize between arms, temperature/clock logging, GPU-exclusive lease and matched anchor semantics. Estimate storage main effect, hidden-state main effect, and interaction with paired per-observation differences and bootstrap CI clustered by scenario (not by repeat).

**T0–T4/T6 gates:** T0 structural tests and fault injection; T1 one-load actual-model parity smoke, then multi-decision smoke; T2 six-observation screening and ~36-observation confirmation (2 warmups + 5 timed reps per obs/arm, unless measured variance or thermal budget requires a preregistered change); T3 genuine consecutive aged-cache replay with source-age maps and decisions from saved trajectories, distinct from rebuilt-anchor timing; T4 same nine LIBERO Spatial regression scenarios (tasks 4/5/7 × states 0/1/2, seed/settings from original runner) for only finalists; T6 bounded profiler run for unresolved timing attribution. T5 remains deferred. No new rollouts for discarded arms. Full episode runs are restartable at scenario boundaries, and every arm gets fresh environment/policy/cache state.

**Accuracy/latency reporting:** semantic/action correctness and cache invariants first; then paired median/mean/P95 latency with per-scenario results, 95% paired intervals, end-to-end policy time, prefill, selection/storage overhead, projection rows actually skipped, estimated FLOPs separately. Use five repeats per observation as technical repeats, not five independent episodes. Run contemporary Fresh interleaved with each finalist. Report failures, OOMs, thermal throttling, warmups, GPU clocks, CPU affinity and power mode.

## Dataset, selection, seeds, output and restore contract

Use existing saved LIBERO Spatial regression observations (9 scenarios; obtain the exact observation-key list from the saved matched benchmark manifest, not by resampling without provenance). Proposed screening selection: two stable frame IDs per task family, including the same fixed states selected deterministically from existing keys; freeze a CSV with observation hash, task/state, source run and episode/step before timing. T2 confirmation uses four representative observations per task/state scenario (36); repeats default 5, warmups 2, seed `20261208` for pairing order. Closed-loop uses task IDs 4,5,7; state IDs 0,1,2; original seed/horizon/settings from B0/B1 runner, verifying before launch. No prior final holdout is claimed: this is a previously examined regression suite.

For each timing run: write run header to temporary directory; acquire single GPU queue lease; record device/container/runtime; load model once per defined batch; warm up; synchronize and time; validate action/mask/cache outputs; write each pair atomically; reset simulator and cache; restore model to immutable checkpoint; synchronize/clear only between configurations; update status/history. On interruption, complete atomic row is resumable; partial timed rows are excluded. Do not delete logs or overwrite existing phase artifacts.

Create `CEO_V2/` as a new immutable output subtree under `experiments/kv_cache/outputs/level1_level2_execution_optimization/`. Each package has configuration, runtime manifest, input manifest, validation, raw metrics, status/history and report. Final master report links to package reports. Store source diff and all per-run hashes. Large traces remain ignored local files with path/checksum metadata. Per the F0 review, publish validated compact artifacts/status snapshots incrementally to the existing research branch; never publish incomplete or unvalidated implementation/results as accepted. Verify each remote SHA. No additional publication approval is required for in-scope validated artifacts.

## Proposed workload and resources (estimate, not execution)

**Correction:** the original package groups sum to 25 selective arm-runs, not 24. The corrected screen is 29 arm-runs after adding one contemporary Fresh control to each of four package blocks: CEO‑V2.1 has five arms (selective reference + 3 singles + combined); CEO‑V2.2 has five (B2 + 3/4 storage variants; retained-only conditional); CEO‑V2.3 has six (C2 + 4 singles + combined); CEO‑V2.4 has five (selector baseline + 3 singles + combined); capture controls add four (B2/B3 × on/off); and Fresh controls add four. Total = 5+5+6+5+4+4 = **29 arms**. Use six identical observations per block, two warmups and five timed repetitions: **29×6×7 = 1,218 calls**, consisting of 870 timed arm calls and 348 warmups. Fresh is repeated per package block for contemporaneity; selective references are present in each relevant block. Build one independent Fresh anchor per observation per package block: up to **24 supporting anchor-inference calls**. No controls or anchors are reused across blocks in this conservative count.

Confirmation is escalation-based, not automatic. At most the best promising individual/combined candidate in each of four packages advances; each compares treatment, corresponding unoptimized selective reference, and contemporary Fresh on 36 observations, 2 warmups + 5 timed reps: **4×3×36×7 = 3,024 calls maximum**, including 2,160 timed and 864 warmups. Rebuild one matching fresh anchor per observation per candidate block: up to 144 support calls. The factorial includes all required contemporary arms: Fresh, V2-L1-COW, V2-L1-IP, V2-L2-COW and V2-L2-IP, plus recovered B2, B3 and C2 references where needed; eight arms ×36×7 = **2,016 calls** (1,440 timed, 576 warmup), plus 36 anchor builds. These limits are caps: advance fewer candidates when screening is unpromising; do not automatically expand every intervention. T1 actual-model smoke is up to four configurations × five sequential decisions = 20 calls, including each sequence's initial full refresh. T0 CPU structural tests have zero inference calls. Optional T6 profiling is at most five packages × three observations × three traced repetitions = **45 supporting calls**; profiler calls never enter primary latency statistics.

**T3-S short aged-cache validation:** use nine saved scenario sequences ×20 consecutive decisions. First run the four applicable unoptimized selective references sequentially to create authentic source snapshots and source-age maps (up to 4×180 =720 calls; the same run supplies reference evolving replay). Restore identical snapshots/state/masks into reference and optimized implementations for up to three checkpoints per scenario (step/age coverage) to compare selective-vs-selective execution parity (4×27×2 =216 calls). Then run four independently evolving optimized caches over the same 180 observations each (720 calls) and one Fresh comparator over those observations (180 calls): **up to 1,836 T3-S calls**. Count a call once even when it both captures the baseline snapshot and contributes to reference replay. T3-S must exercise actual reuse, a source-age transition, and a refresh; if no valid adjacent source frames exist, stop and report missing data.

**T3-F full aged replay** is reserved for finalists or unresolved correctness issues; it is not automatic. For up to two finalists, their two corresponding selective references, and Fresh over all 1,041 available consecutive observations: at most **5×1,041=5,205 calls**. If references differ or snapshot provenance is missing, refine this count before running. T3-F is fixed-observation trajectory replay, not closed-loop equivalence.

**T4 closed loop:** after factorial/T3-S gates, run Fresh + best validated Level 1 + best validated Level 2, nine scenarios each = **27 episodes maximum**; if only one selective finalist qualifies, Fresh + that finalist = **18 episodes**. Historical decision counts imply about 115–146 decisions per episode, hence 3,105–3,942 policy calls for 27 episodes (2,070–2,628 for 18). Historical policy latency implies approximately **15–22 minutes of policy inference per nine-episode arm**. The reports do not provide defensible separate historical wall-clock measurements for simulator stepping/resets, model loading, logging, or orchestration. Those overheads are therefore **unknown before F1** and must be measured separately as phase wall time minus synchronized policy-inference time; do not quote the former 2–4 hour estimate as measured or supported. Record model load once per arm, task reset time per episode, simulator-step time, log/serialization time, queue wait, and orchestration/report time independently.

Conservative initial total excluding optional T3-F is **11,468–12,305 inference calls** including timed calls, warmups, anchor construction, smoke, T3-S, optional T6 profile and T4 policy decisions. Supporting calls comprise 1,788 warmups, 204 anchor builds, 20 T1 smoke calls, 1,836 T3-S validation calls and 45 optional profiler calls; primary timed/success-policy calls comprise 870 screen, 2,160 confirmation, 1,440 factorial and 3,105–3,942 T4 decisions. Optional T3-F adds up to 5,205 calls, for 16,673–17,510 total. These are planning caps and dependent arms may be omitted at gates; they are not execution-time measurements. GPU work is serialized and runtime should be recalculated after the first approved screen using observed throughput and thermal behavior.

### Control/treatment definitions

| Ablation | Control | Treatment(s) | Paired input and primary contrast |
|---|---|---|---|
| CEO‑V2.1 write plan | Existing B2/B3 path | Immutable validated write plan | Same cache state; end-to-end manager and policy scope, exact commit/provenance. |
| CEO‑V2.1 diagnostic audit | Existing production audits | Move/remove redundant diagnostic tensor audits, retaining equivalent pre/post correctness gates | Same path, mask and cache; separate audit cost from policy computation. |
| CEO‑V2.1 C2 positions | Existing repeated position readbacks | Eliminate only duplicate reads after proving invariance | Same C2 positions, masks and outputs; parity exact. |
| CEO‑V2.1 combined | Existing baseline | Individually accepted cleanup combination | Paired same observations; combination must preserve each standalone invariant. |
| CEO‑V2.2 shallow COW | B2 deep snapshot | Shallow snapshot with explicit immutable ownership | Same source and writes; alias/fault injection plus timing. |
| CEO‑V2.2 bootstrap | Existing B2 initialization | Remove redundant bootstrap copies only | Same initial cache values and first refresh; compare setup and steady-state separately. |
| CEO‑V2.2 retained-only | Existing B2 complete source staging | Stage only retained data, conditional on measured copy cost | Same selected rows and source ownership; reject on alias or stale-value evidence. |
| CEO‑V2.2 in-place | Existing B3 transaction | Optimized B3 transaction | Same mutation set and rollback semantics; compare against optimized COW. |
| CEO‑V2.3 index | Existing per-decision index/remap | Cached five-stage index/remapping plan | Same C2 sequence and row set. |
| CEO‑V2.3 mask | Existing mask construction | Cache identical rectangular causal masks | Same mask bits, positions, dtype/device; invalidation test for changed shape. |
| CEO‑V2.3 RoPE | Existing RoPE preparation | Reuse invariant preparation | Same absolute positions/cache positions and resulting attention. |
| CEO‑V2.3 gather | Existing hidden-state gathers | Remove verified duplicate late gathers | Same hidden states at every retained layer. |
| CEO‑V2.4 features | Existing selector DINO prep | Share one exact feature prep | Same feature tensor and policy pathway; no second DINO pass. |
| CEO‑V2.4 readbacks | Existing semantic/gripper transfers | Consolidate readback | Same scores and masks, transfer/sync time isolated. |
| CEO‑V2.4 attention | Existing relevance materialization | Defer until next step needs it | Same previous-step attention scores and ranking. |
| Capture control | B2/B3 × capture off/on | Factorial capture contrast | Frozen selector/cache; isolates relevance capture/materialization without changing selection. |
| CEO‑V2.5 factorial | Contemporary Fresh + accepted reference | L1-COW/full, L1-IP/full, L2-COW/progressive, L2-IP/progressive | Same paired observations; estimate storage, Level 2 and interaction effects. |

### Genuine aged-cache replay

Do not use the existing matched-anchor benchmark as an aged-cache test. Select exact saved sequential observations from the nine D replay trajectories, preserving task/state, demo, step order, pre-action RGB hash and source-run identity. Manifest each scenario/frame with input/prompt hashes, cache source-step/age maps, selector counters, previous assembled attention and source step, masks, and tensor layouts. Start each reference trajectory from one independent full-prefill cache at frame 0, then process consecutive frames with its actual selector, previous-decision attention and rolling K/V; never rebuild a fresh anchor mid-sequence. Persist immutable deep snapshots at selected age checkpoints. Restore independent clones of snapshot K/V and selector state for each paired implementation; hash contents before/after restore and assert no storage aliasing. Feed identical pre-action observation, prompt, positions, masks and source-step maps to original and optimized selective implementations. Compare K/V contents, action tokens/decoded actions, provenance and next-decision state. Separately run independently evolving optimized and reference caches over the sequence; Fresh is an additional same-observation comparator only, never a substitute for selective reference. No simulator actions are applied in T3, so report trajectory replay, not closed-loop equivalence. Validate one hand-traced sequence per scenario, including real reuse, source-age increase and refresh. If consecutive saved observations or selector provenance are missing, mark T3 blocked; do not synthesize aged evidence.

### Runtime provenance recovery inside Jetson container

At F1, use the authorized Jetson host session. Record host identity, Docker context, `docker ps`, image digest, mounts, entrypoint, user, GPU allocation and container processes. On Jetson use `tegrastats` (`nvidia-smi` is unsupported here); do not alter socket permissions or stop containers. Inside the exact measurement process, after actual imports/model load, record `sys.executable`, `sys.path`, `importlib.util.find_spec('experiments.kv_cache.experiments.adaptive_hybrid_kv_runner').origin`, each module’s resolved `__file__` and SHA-256, host-injected source commit plus dirty-tree/diff hash, mounted source path, package versions, model/checkpoint hashes and device/runtime metadata. The target container’s worktree `.git` pointer currently references host Git metadata unavailable in its mount, so inject the host commit and report that limitation. Compare the imported runner with current `ac0f…` and historical `bdf4665d…`; inspect import shadowing/pyc/mounts if unexpected. Capture the manifest and stdout/stderr from the same measurement process for every run. This verifies current/future process provenance, not prior imports; if legacy runtime imports cannot be recovered, label legacy results “runtime import unverified” and establish contemporary reproducible controls.

### Jetson access and GPU scheduling gate

The current session has authorized Docker access on the Jetson host and can inspect the validated container. Read-only checks show `trackb-v1-coco-object-20261126`, image `openvla-talk2dino-siglip:20261116`, container process `sleep infinity`, and approximately 6.745 GiB memory use. Host process `probe_aj2.py` is CPU-intensive and advertises `--gpu`; two brief `tegrastats` samples showed `GR3D_FREQ 0%`, which does not establish future GPU exclusivity. **GPU work is waiting for an exclusive scheduling window.** Before each slot, the Lead checks host/container processes, telemetry, disk and labmate use, obtains the lab’s exclusive window, and records acquire/release. Use a single FIFO GPU queue. No stop/kill/permission/daemon changes; if occupied, wait and report `waiting_for_gpu`.

### F1–F4 researcher feedback

F1 is implementation report; F2 is preflight/provenance validation; F3 is measured execution/progress; F4 is independent validation/final reporting. Before each GPU package expose its exact command, source/runtime identity, config IDs, observation IDs/cache-source protocol, expected calls, acceptance gates and independent-validation status. Validated compact artifacts and status snapshots may be published incrementally; incomplete/unvalidated implementation is not presented as accepted results. Local status is live; GitHub is a timestamped snapshot with source commit and run IDs.

Exact artifacts and triggers: `CEO_V2/EXPERIMENT_DESIGN.md` frozen at approval; `EXECUTION_PLAN.md` updated before each package/command change; `AGENT_ASSIGNMENTS.json` updated at assignment/handoff; `IMPLEMENTATION_REPORT.md` after each code package; the immutable per-run `RUNTIME_MANIFEST.json` is captured by the same process **after actual module imports and model loading but before any timed call**; `RUN_STATUS.json` atomically on each stage/arm/scenario/retry transition; append-only `RUN_HISTORY.jsonl` on every state change; `VALIDATION_REPORT.md` signed by independent validator before timing and finalists; `MASTER_EXPERIMENT_REPORT.md` after each validated package and finalized at F4. Status enumerates stage, package/run ID, local/published state, percent only where denominator is defined, last valid artifact, active host/container/PID/session, GPU queue, failure/recovery and exact resume command.

Historical 0.85–1.01 s mean policy latency and 115–146 steps/episode imply about 15–22 minutes of pure policy inference for a nine-episode arm. Historical reports do not give separate wall-clock duration for simulator/reset, model load, logging or orchestration; those remain unestimated until instrumented. Measure each separately and do not make an unsupported overhead estimate. Prior matched-prefill timings do not justify hours-per-arm claims. Profiler traces are targeted diagnostics, not primary timing evidence.

If T0 parity fails, skip all GPU screening for that arm. If T1 fails, skip T2/T3/T4 for that arm. A six-observation screen is a screening signal, not a narrow-CI rejection gate: if effect is plausible but uncertain, expand matched confirmation where useful. Reject only for correctness/behavior failure, nonpositive measured effect at adequately powered confirmation, or unexplained material tail regression. Small individually beneficial changes may be combined only if the combination is independently measured. If Jetson is shared or thermally unstable, pause without interfering with others and record the gate as blocked; no concurrent GPU benchmark.

## Proposed execution commands

These must be reviewed in the target container after approval; this F0 plan does not run them.

```bash
# CPU-only structural tests (discover exact test paths first)
python -m pytest experiments/kv_cache/experiments/level1_level2_execution_optimization/tests -q

# existing baseline matched preflight and benchmark
python -m experiments.kv_cache.experiments.level1_level2_execution_optimization.matched_b2_b3_benchmark --preflight-only
python -m experiments.kv_cache.experiments.level1_level2_execution_optimization.matched_b2_b3_benchmark --per-scenario 4 --repeats 5 --seed 20261208 --arms Fresh,B2,B3

# use only after source inspection confirms exact CLI and safety
python -m experiments.kv_cache.experiments.level1_level2_execution_optimization.run_level1_live --help
python -m experiments.kv_cache.experiments.level1_level2_execution_optimization.run_level2_hidden_state --help
```

## Progress, evidence and publication contract

The authoritative experiment subtree after approval is `experiments/kv_cache/outputs/level1_level2_execution_optimization/CEO_V2/`. The F0 plan documents in `CEO_V2_F0/` were published in the reviewed baseline commit `c27ebcbcce5f0e03dc178ea364519b723391308b`; `F0_AMENDMENT_1.md` and subsequent status changes are local until their validated incremental publication. Each F1/F2/F3/F4 transition updates the live status atomically and appends one JSONL event; the GPU worker never edits historical phase outputs.

| Artifact | Location | Update trigger / contents |
|---|---|---|
| `EXPERIMENT_DESIGN.md` | `CEO_V2/EXPERIMENT_DESIGN.md` | Frozen on approval; only revised by versioned protocol amendment with researcher agreement. |
| `EXECUTION_PLAN.md` | `CEO_V2/EXECUTION_PLAN.md` | Before each package starts and when a dependency or command changes; include exact command/arm/input selection. |
| `AGENT_ASSIGNMENTS.json` | `CEO_V2/AGENT_ASSIGNMENTS.json` | At assignment, handoff, or ownership change; include worktree/branch and GPU queue slot. |
| `IMPLEMENTATION_REPORT.md` | `CEO_V2/<package>/IMPLEMENTATION_REPORT.md` | After each isolated change; list commit, files, mechanism, test and remaining concerns. |
| `RUNTIME_MANIFEST.json` | each immutable run directory | Captured from the actual measurement process after imports and model loading, before timed calls; includes source/module hashes, OpenVLA snapshot and shards, processor/tokenizer identity, auxiliary checkpoint/container/runtime/GPU, configuration, input IDs and command. Complete before timing/T0-T1 comparison. CEO-V2 run directories are unique and refuse existing manifests/sample/latency outputs. |
| `RUN_STATUS.json` | `CEO_V2/RUN_STATUS.json` plus package/run copy | Atomic update on stage transition, run start/finish, recoverable error, retry, or stop. Includes current run ID, stage, last valid checkpoint/artifact, failure and exact resume command. |
| `RUN_HISTORY.jsonl` | `CEO_V2/RUN_HISTORY.jsonl` | Append-only on each state transition/retry/validation decision/publication; timestamp, old/new state, run ID, commit and evidence path. |
| `VALIDATION_REPORT.md` | `CEO_V2/<package>/VALIDATION_REPORT.md` | Independent validator sign-off before any timing arm and again before finalist policy evaluation. |
| `MASTER_EXPERIMENT_REPORT.md` | `CEO_V2/MASTER_EXPERIMENT_REPORT.md` | Updated only after a package is validated; summarize paired metrics, uncertainty, per-scenario results, excluded data, deviations and limitations. |

Progress messages to the researcher follow the corrected lifecycle: **F1 implementation report; F2 preflight/provenance validation before measured execution; F3 experiment execution/progress; F4 independent validation and final publication.** Runtime provenance recovery is the first mandatory gate inside the approved program. Before each GPU package expose the exact command, source commit/runtime identity, configuration IDs, observation IDs/cache-source protocol, expected call count, acceptance gates, and independent validation status. Status distinguishes `local_live` from `published_snapshot`; GitHub SHA/link are recorded only after push and `git ls-remote` or GitHub branch-ref verification. Validated compact artifacts may be published incrementally; incomplete/unvalidated implementations must not be published as accepted results. Existing `persistent_pipeline.py` / `publish_when_complete.py` can inform restartable orchestration, but must be audited before reuse.

## Infrastructure assessment

Already present and reusable: B2/B3 matched-input timing with anchor reset and randomized ordering (`matched_b2_b3_benchmark.py`); C2 schedule/runtime and scenario reporting (`run_level2_hidden_state.py`); persistent pipeline and publish helpers; atomic JSON/CSV helpers in the run scripts; phase-level `RUN_STATUS.json`; top-level `artifact_manifest.json`; cache-ownership and rolling-provenance validation from B; live Level 1/Level 2 smoke paths; source-aligned temporal replay and candidate reports from D; existing unit tests for in-place cache, hidden-state skip and temporal selection.

Small additions likely needed after approval: a CEO-V2 run registry and immutable package/run IDs; source-import manifest emitted from inside the target container at actual import time; GPU queue/lease and machine/clock/thermal capture; paired bootstrap/clustered uncertainty report; failure-injection tests for each newly changed transaction; a true aged-cache replay adapter if existing saved trajectory format cannot feed every decision without simulator actions; and independent validator output separated from author-generated metrics. Reuse existing JSON/CSV writers and supervisors; do not rebuild a general experiment framework.

The preceding host snapshot and its explicit-window conclusion were superseded on 2026-12-09 by protocol v1.1 and `F0_AMENDMENT_2.md`. Current resource evidence and the v1.1 proceed/pause decision are recorded in that amendment and updated in the live CEO-V2 status.

Potential blockers: container worktree Git metadata points to a host-only admin path; historical import manifests may be insufficient; missing `cv2` import and NumPy 2.5.2/SciPy compatibility warning require preflight assessment without changing the validated image; no existing harness may preserve aged K/V/selector snapshots; profiler availability; thermal variance. The nine-scenario suite has prior exposure and cannot be called blind validation.

## Management protocol v1.1 (superseding operational conflicts)

The user's v1.1 instruction and `CEO_V2_F0/F0_AMENDMENT_2.md` supersede all references above and in Amendment 1 to an explicit exclusive GPU reservation, lease, or window as a default prerequisite. Check Docker and host processes plus `tegrastats` before each serialized GPU stage. Proceed when no conflicting GPU workload is present; pause and coordinate only for an actual conflict or applicable lab policy. Reuse the established container, mounts, runners, phase status/history, and publication workflow. Do not create a new reservation/queue system or add an approval gate. This operational change does not modify scientific controls, acceptance criteria, source provenance, or validation requirements.
