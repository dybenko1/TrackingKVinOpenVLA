# CEO-V2 F0 — Technical Execution Plan

This plan is for approval. All commands below are proposals and have **not** been run. Paths are relative to the isolated `trackb-dense-grounding-v2` worktree. Use the existing validated container and Jetson; GPU commands must be serialized.

## 0. Provenance and harness gate — CEO‑V2.0

**Reuse:** `experiments/kv_cache/experiments/adaptive_hybrid_kv_runner.py` (`AdaptiveRollingKVSkip`, `attention_scores_from_assembled`, `run_episode`); `e3_global_hybrid_r5/e3_bg_streak5.py`; `level1_level2_execution_optimization/run_level1_live.py` (`install_runtime`, `load_models`, `fixed_mask_preflight`); `run_level2_hidden_state.py` (`patch_hidden_runtime`, `prep_runtime`); existing `artifact_manifest.json`, run configuration and status files.

**Plan:** (1) reconcile the current `ac0f…` file and historical `bdf4665d…` file against each output’s recorded source revision; (2) inspect container image/digest, mounted source path, Python import path, `sys.modules` origin and loaded file SHA for B2/B3 and matched benchmark; (3) tie checkpoint, tokenizer/processor, config, CUDA/PyTorch/Transformers/SDPA backend and GPU model to each result; (4) recover actual imported files from run metadata/logs if possible; if impossible, mark legacy runs provenance-limited and build a new source-faithful baseline. Do not edit the existing adaptive runner to “fix” history.

**Proposed commands after approval:**

```bash
cd /opt/openvla/cache/worktrees/trackb-dense-grounding-v2
python -m experiments.kv_cache.experiments.level1_level2_execution_optimization.matched_b2_b3_benchmark --preflight-only
python -m experiments.kv_cache.experiments.level1_level2_execution_optimization.run_level1_live --help
python -m experiments.kv_cache.experiments.level1_level2_execution_optimization.run_level2_hidden_state --help
```

The preflight is read-only only if code review confirms its behavior. Before running, record command/source hash and inspect flags. The current execution environment cannot inspect the remote Docker daemon/tmux: stored PIDs `61169, 61260, 61247, 58006, 64533` are absent from local `ps`, and tmux socket access returns `Operation not permitted`. On the authorized Jetson host, the operator must verify actual Docker processes/sessions before starting the queue; do not infer remote idleness from local absence.

## 1. Shared execution cleanup — CEO‑V2.1

**Likely files:** `experiments/kv_cache/experiments/level1_level2_execution_optimization/fast_inference.py` (`fast_policy_call_with_ids`, prefill/cache clone and timing); `inplace_kv_cache.py` (`InPlaceRollingKVCache` transactions); `run_level1_live.py`; `run_level2_hidden_state.py`; focused tests under the package’s existing test directory (locate with `rg --files`).

Create a one-change-per-run branch/worktree for: `PLAN` immutable validated per-decision write-plan; `AUDIT` remove redundant diagnostic tensor audits from timed production path while retaining equivalent out-of-timer validation; `POS` remove duplicate C2 layerwise position readbacks only after confirming positions are invariant/available; `COMBINED` apply only individually accepted changes. Add a typed immutable plan with source/destination indices, layer/shape/dtype/transaction ID; validate once before mutation; ensure commit/rollback and fail-closed semantics. Audit removal cannot remove a correctness guard unless an equivalent boundary guard remains.

**Validation:** injected duplicate/missing/out-of-range indices, shape mismatch, stale transaction, exception during write, and rollback; exact source K/V and cache provenance before/after; decision-to-decision parity; CPU unit tests first, then one actual model smoke. No timing arm is launched until structural and behavior parity passes.

## 2. Level 1 storage — CEO‑V2.2

**Reuse:** `inplace_kv_cache.py`, `fast_inference.py`, `matched_b2_b3_benchmark.py` (`select_pairs`, per-image fresh anchor outside timed interval, `--per-scenario`, `--repeats`, `--seed`, `--arms`); `run_level1_live.py` for integration/episode metrics.

**Isolated arms:** (a) B2 COW + shallow snapshot with explicit immutable ownership and alias checks; (b) B2 without redundant bootstrap snapshots; (c) retained-only staging only if CPU/CUDA traces show full-source copy is a cost and mutation is proven isolated; (d) optimized B3 in-place transaction; (e) combine accepted storage cleanups. Compare optimized COW/IP on identical observations, masks, prefill anchor, cache source and call order. Do not change the complete source-copy behavior at the same time as the first shallow-snapshot test.

**Test and benchmark proposal:** package unit tests and failure injection; live 5-decision smoke; then matched manager-only call:

```bash
python -m experiments.kv_cache.experiments.level1_level2_execution_optimization.matched_b2_b3_benchmark --preflight-only
python -m experiments.kv_cache.experiments.level1_level2_execution_optimization.matched_b2_b3_benchmark --per-scenario 4 --repeats 5 --seed 20261208 --arms Fresh,B2,B3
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

Create `CEO_V2/` as a new immutable output subtree under `experiments/kv_cache/outputs/level1_level2_execution_optimization/`. Each package has configuration, runtime manifest, input manifest, validation, raw metrics, status/history and report. Final master report links to package reports. Store source diff and all per-run hashes. Large traces remain ignored local files with path/checksum metadata; publish compact summaries only after a separately authorized implementation/publication phase.

## Proposed workload and resources (estimate, not execution)

GPU work is serialized. The explicit screening matrix is up to 24 arm-runs: CEO‑V2.1 baseline + three single cleanups + combined (5); CEO‑V2.2 B2 reference + shallow COW + no-bootstrap + conditional retained-only + optimized B3 (5; retained-only omitted if no evidence); CEO‑V2.3 C2 reference + four single Level 2 changes + accepted combination (6); CEO‑V2.4 selector baseline + three single changes + combination (5); plus B2/B3 × capture on/off controls (4). At six identical observations, two warmups and five timed reps, the upper bound is **24 × 6 × 7 = 1,008 inference calls** (warmups included; no cross-run control reuse assumed). If the retained-only arm is not evidence-supported, 42 calls are removed.

For confirmation, carry forward the best single treatment per package (four package winners maximum), each paired with its contemporary reference on 36 observations × (2 warmups + 5 timed repetitions): **4 × 2 × 36 × 7 = 2,016 calls maximum**. Then factorial confirmation of four arms on the same 36 observations is **4 × 36 × 7 = 1,008 calls**. Reuse prior measurements only if source/config/input hashes and timing/thermal window match exactly; the conservative budget assumes none are reused. T1 actual-model smoke: four arms × five sequential decisions = **20 calls**. Total matched/smoke calls before aged replay and closed-loop runs: **4,052**. Optional T6 profiler: one short 3-observation × 3-repeat trace per unresolved package, budgeted at 45 calls for five packages; profiler calls do not enter primary timing statistics.

T3 uses the nine saved scenario trajectories with 1,041 recorded decisions (source-aligned replay count from prior D). For each of four factorial treatments plus one per-observation Fresh comparator, the maximum is **5 × 1,041 = 5,205 calls**. This is fixed-observation replay, not simulator interaction. T4 is four finalist arms × nine episodes = **36 closed-loop episodes maximum**; historical runs average approximately 115–146 decisions/episode, so estimate 4,140–5,256 policy calls, not a fixed count. Total planned workload at the cap is therefore **13,397–14,513 inference calls**, plus any separately authorized retries; **36 episodes**. If only two finalists qualify, T4 is 18 episodes and reduces the estimate by about 2,070–2,628 calls. These are upper-bound planning counts, not measured durations. Previous full-policy timings of ~0.85–1.01 s/decision imply roughly 2–4 hours per nine-episode arm before setup/reporting; four arms approximately 8–16 hours. The target host’s clocks, thermal state and GPU contention must be measured at F1. No execution now.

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

Do not use the existing matched-anchor benchmark as an aged-cache test. Select the exact saved sequential observations in the nine scenario trajectories from the D replay manifest, preserving task/state, demo, step ordering, RGB hash, and source-run identity. For each arm and trajectory: initialize a single cache with one independent full prefill at frame 0; then process frames 1…N in order using the actual decision selector and prior assembled attention from the immediately preceding decision; carry the rolling source cache and per-token source-step/age maps forward without rebuilding a fresh anchor. At every step record source indices, refreshed/reused rows, K/V values, attention source step, token positions, action IDs/logits, cache transaction outcome, and current fresh reference output. Do not apply actions to the simulator in T3. Compare current-step selective outputs to a full-Fresh forward on the same RGB (comparator has separate cache and cannot mutate the rolling arm); this distinguishes numerical/error growth from input aging. Validate at least one hand-traced sequence per scenario and verify ages exceed one and sources update only on selected rows. If saved observations lack consecutive coverage or their selector provenance is incomplete, mark T3 blocked and generate no synthetic “aged” sequence; only acquire actual consecutive saved observations from existing logs, without new rollout. Report this as trajectory replay, not closed-loop equivalence.

### Runtime provenance recovery inside Jetson container

At F1, connect only through an already authorized lab SSH/Jetson session. First record host identity, `nvidia-smi`/Jetson telemetry, Docker context and `docker ps`; inspect the target container’s image digest, mounts, entrypoint, user, GPU allocation and existing process list. Do not alter socket permissions or stop containers. Inside the exact container used for measurement, run a provenance wrapper that records `sys.executable`, `sys.path`, `importlib.util.find_spec('experiments.kv_cache.experiments.adaptive_hybrid_kv_runner').origin`, the resolved imported module `__file__`, SHA-256 of that file, `git rev-parse HEAD`, `git status --short`, mounted source path, package versions, model/checkpoint hashes and loaded module hash after actual import. Have the runner write those values into `RUNTIME_MANIFEST.json` from the same process that loads the model. Compare to `ac0f…` and historical `bdf4665d…`; inspect pyc/import shadowing and mounted worktree if the runtime hash is unexpected. Repeat for each benchmark process and persist stdout/stderr. Existing run files may establish what was intended but do not substitute for in-process proof. If past process import evidence cannot be recovered, label legacy runs “runtime import unverified” and establish a new reproducible control.

### Jetson access and GPU scheduling gate

F1 requires a user/authorized host session with read access to the running Jetson Docker daemon and the validated container; this Codex shell cannot access the tmux socket or remote Docker and cannot claim GPU exclusivity. Before every GPU slot, the queue owner checks host/container processes, current GPU memory/thermal/power/load, persistent disk and active labmate work; obtains explicit exclusive scheduling window through the existing lab procedure; records acquisition and release. The queue is FIFO by approved run manifest, one GPU benchmark/model load at a time. No `docker stop`, process kill, permission change, daemon reconfiguration or security bypass. If occupied, wait and report `waiting_for_gpu`; do not run a parallel job.

### F1–F4 researcher feedback

On approval, F1 starts with provenance and frozen design; researcher receives the link to live local status and a progress note when source/runtime verification passes or fails. F2 implementation is reported per package with code commit, tests and independent validation status before its GPU slot. F3 reports screening/confirmation progress after each arm or scenario, including failures and timing uncertainty; no cumulative success claims before denominators are complete. F4 sends the validated factorial and closed-loop table, deviations, limitations, local report link, then publication SHA/link only after separate publication authorization and remote verification. Current local status is authoritative for live execution; GitHub is a snapshot, timestamped with source commit and run IDs.

Exact artifacts and triggers: `CEO_V2/EXPERIMENT_DESIGN.md` frozen at approval; `EXECUTION_PLAN.md` updated before each package/command change; `AGENT_ASSIGNMENTS.json` updated at assignment/handoff; `IMPLEMENTATION_REPORT.md` after each code package; `RUNTIME_MANIFEST.json` before every model load and confirmed in-process; `RUN_STATUS.json` atomically on each stage/arm/scenario/retry transition; append-only `RUN_HISTORY.jsonl` on every state change; `VALIDATION_REPORT.md` signed by independent validator before timing and finalists; `MASTER_EXPERIMENT_REPORT.md` after each validated package and finalized at F4. Status enumerates stage, package/run ID, local/published state, percent only where denominator is defined, last valid artifact, active host/container/PID/session, GPU queue, failure/recovery and exact resume command.

Prior full-policy mean timings are ~0.85–1.01 s/decision; 9 episodes averaged 115–146 steps in the master report. Thus one 9-episode arm is roughly 2–4 hours of policy decision time plus environment setup/reset/reporting; four arms roughly 8–16 hours. 36 observation × 5 repeat matched screens at ~0.25–0.32 s prefill or ~0.85–1.0 s full call are roughly 1–3 GPU hours per arm-set before model loading/profiling. These are planning estimates only; clocks, thermal limits and existing GPU use can shift them substantially. The Jetson must be checked for available RAM/storage and competing work after approval. Profiler traces are limited to one targeted short run per unresolved package; profiler output is never the primary latency estimate.

If T0 parity fails, skip all GPU screening for that arm. If T1 fails, skip T2/T3/T4 for that arm. If T2 confidence interval fails practical threshold or parity/behavior fails, do not spend T4 on it. If Jetson is shared or thermally unstable, pause without interfering with others and record the gate as blocked; no concurrent GPU benchmark.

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

The authoritative experiment subtree after approval is `experiments/kv_cache/outputs/level1_level2_execution_optimization/CEO_V2/`. The F0 proposal documents are here in `CEO_V2_F0/`; they are a local-only planning snapshot. Each F1/F2/F3/F4 transition updates these files atomically and appends one JSONL event; the GPU worker never edits historical phase outputs.

| Artifact | Location | Update trigger / contents |
|---|---|---|
| `EXPERIMENT_DESIGN.md` | `CEO_V2/EXPERIMENT_DESIGN.md` | Frozen on approval; only revised by versioned protocol amendment with researcher agreement. |
| `EXECUTION_PLAN.md` | `CEO_V2/EXECUTION_PLAN.md` | Before each package starts and when a dependency or command changes; include exact command/arm/input selection. |
| `AGENT_ASSIGNMENTS.json` | `CEO_V2/AGENT_ASSIGNMENTS.json` | At assignment, handoff, or ownership change; include worktree/branch and GPU queue slot. |
| `IMPLEMENTATION_REPORT.md` | `CEO_V2/<package>/IMPLEMENTATION_REPORT.md` | After each isolated change; list commit, files, mechanism, test and remaining concerns. |
| `RUNTIME_MANIFEST.json` | each immutable run directory | Written before model load; source/module hashes, checkpoint/container/runtime/GPU, configuration, input IDs and command. Complete before T0/T1. |
| `RUN_STATUS.json` | `CEO_V2/RUN_STATUS.json` plus package/run copy | Atomic update on stage transition, run start/finish, recoverable error, retry, or stop. Includes current run ID, stage, last valid checkpoint/artifact, failure and exact resume command. |
| `RUN_HISTORY.jsonl` | `CEO_V2/RUN_HISTORY.jsonl` | Append-only on each state transition/retry/validation decision/publication; timestamp, old/new state, run ID, commit and evidence path. |
| `VALIDATION_REPORT.md` | `CEO_V2/<package>/VALIDATION_REPORT.md` | Independent validator sign-off before any timing arm and again before finalist policy evaluation. |
| `MASTER_EXPERIMENT_REPORT.md` | `CEO_V2/MASTER_EXPERIMENT_REPORT.md` | Updated only after a package is validated; summarize paired metrics, uncertainty, per-scenario results, excluded data, deviations and limitations. |

Progress messages to the researcher occur at F1 approval/start, each package gate pass/fail, first valid matched benchmark, any blocker/recovery, factorial completion, and final report. Status must distinguish `local_live` from `published_snapshot`; GitHub SHA and link are recorded only after push and `git ls-remote` verification. No automatic commit/push occurs before the researcher authorizes implementation/publication. Existing `persistent_pipeline.py` / `publish_when_complete.py` can inform restartable orchestration, but must be audited before reuse; a publication step should be disabled until specifically authorized.

## Infrastructure assessment

Already present and reusable: B2/B3 matched-input timing with anchor reset and randomized ordering (`matched_b2_b3_benchmark.py`); C2 schedule/runtime and scenario reporting (`run_level2_hidden_state.py`); persistent pipeline and publish helpers; atomic JSON/CSV helpers in the run scripts; phase-level `RUN_STATUS.json`; top-level `artifact_manifest.json`; cache-ownership and rolling-provenance validation from B; live Level 1/Level 2 smoke paths; source-aligned temporal replay and candidate reports from D; existing unit tests for in-place cache, hidden-state skip and temporal selection.

Small additions likely needed after approval: a CEO-V2 run registry and immutable package/run IDs; source-import manifest emitted from inside the target container at actual import time; GPU queue/lease and machine/clock/thermal capture; paired bootstrap/clustered uncertainty report; failure-injection tests for each newly changed transaction; a true aged-cache replay adapter if existing saved trajectory format cannot feed every decision without simulator actions; and independent validator output separated from author-generated metrics. Reuse existing JSON/CSV writers and supervisors; do not rebuild a general experiment framework.

The current local shell confirms the branch and repository artifacts, but remote Docker/tmux control is not available through this session. The stale PID files do not correspond to local live processes, and tmux socket access returns `Operation not permitted`; therefore Jetson occupancy and remote persistence status must be checked on the authorized host during approved F1 preflight. F0 does not use GPU or alter remote state.

Potential blockers: remote Docker/tmux permissions not available from this local shell; uncertain Jetson exclusivity; prior result source-import manifests may be insufficient; no existing genuine aged-cache harness may support interventions without a small provenance extension; profiler stack/permissions; thermal variance; the nine-scenario suite has prior exposure and cannot be called blind validation.
