# V2-MEM-01 — Temporal Update Frequency of Semantic Visual KV Memory

Protocol: `THESIS_EXPERIMENT_MANAGEMENT.md` v1.1 (Box file `2642300128129`, read 2026-12-15).

## Question and hypothesis

Do patches classified as persistent semantic background by V2-E3-Gripper exhibit lower next-observation DINO feature change and longer stable membership than gripper, foreground, and task-relevant background patches? Does that stability correspond to actual per-layer KV reuse and source age?

This is diagnostic only. No selector, cache, model, or inference changes are authorized.

## Parent, scope, and fixed settings

Parent: V2-LATENCY-01, source commit `9c4742931c65b8dff8b36e6872745b59d62a757e`; V2-E3-Gripper, E3 epoch 26, threshold 0.475, gripper radius-one 3x3, inherited top-120 relevance, tasks 4/5/7 and states 0/1/2, seed 7, 10 settling steps, 220 decision horizon, 256 visual patches, 32 decoder layers. No V3 NonAdaptive data are used as parent or mixed into the nine V2 trajectories.

## Phase A: artifact recovery

The nine `cache/datasets/v2_latency_01/episodes/V2-E3-Gripper/*.json` ledgers contain per-decision selector-level `semantic_fg_positions`, `gripper_protected_positions`, `reusable_positions`, fallback/full-refresh flags, and 32-element projection-row/schedule arrays. They do not contain RGB/DINO observations, task-relevance patch IDs, per-layer patch identities, per-token/layer source decisions, or ages. Aggregate row counts will not be used to infer patch identities or source age. Phase A can report only recorded selector masks and per-layer totals.

## Phase B: required additional evidence

Because the exact policy observations and DINO sequences are absent from the ledgers, a defensible feature-drift/source-age analysis requires a passive, sequential rerun of the nine V2 episodes under the verified parent runtime, unless an exact aligned observation archive is found. Instrumentation will be observational: record current patch features and selector masks; capture each layer's actual selected visual positions and source-step/age before and after update; do not alter selection, attention, cache writes, actions, or state. Validate consecutive decisions and action/cache parity before the nine-episode run. Any instrumentation that changes execution semantics invalidates the run.

## Categories and statistics

Exclusive category priority: GRIPPER; FOREGROUND excluding gripper; RELEVANT_BACKGROUND (E3 background protected by inherited task relevance); BACKGROUND (remaining E3 background). Bootstrap/fallback states with unavailable masks are explicitly unknown. Assign category at t-1 for next-step feature-change analyses.

States 0 (three scenarios) are calibration only; states 1-2 (six scenarios) are held-out scenario analysis. Continuous cosine distance `1-cos(F_t,F_(t-1))` is primary. A binary changed threshold, if reported, is fixed from pooled state-0 P95 only; fixed sensitivity thresholds are also reported. Confidence intervals resample episodes/scenarios, not individual patches as independent units.

## Gates and outputs

F2 requires exact loaded source/checkpoint/config provenance, no competing GPU process, runtime mask/token alignment, observational instrumentation parity, and valid two-step source-age bookkeeping. Stop before full replay if parity fails. Report separately consecutive feature drift, source-relative drift, actual KV source age, refresh attribution, and spatial grouping counterfactuals. These are visual-stability proxies, not proof of KV numerical equivalence or safe reuse.

## Execution record — 2026-12-16

All gates passed. Passive hooks were validated against uninstrumented V2 for two consecutive decisions from independently restored incoming cache states. The nine-scenario run then completed with 1,186 per-decision records; analysis validation joined all records to the episode ledgers with zero warnings. See `INSTRUMENTATION_VALIDATION.md`, `validation.json`, and `MEMORY_UPDATE_FREQUENCY_REPORT.md` for measured results. The initial-state-0 calibration cutoff and states-1/2 held-out analysis are documented in the report. Full arrays and high-cardinality tables remain local and are enumerated by `LOCAL_ARTIFACT_MANIFEST.json`.
