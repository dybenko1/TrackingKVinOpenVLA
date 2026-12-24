# KEEP-B-01 — Early-Layer KV Reuse

**Protocol:** `THESIS_EXPERIMENT_MANAGEMENT.md` v1.1  
**Parent:** frozen V2-E3-Gripper at `6f4465c52a9c30d0ddd2fcdc1c17a098d41fc73`  
**Branch:** `thesis/trackb-keep-b-01`

## Question and hypotheses

Does admitting additional already-eligible visual positions for reuse at decoder layer 2 reduce real Llama-prefill and complete policy-call latency while retaining V2 closed-loop performance and acceptable K/V reliability?

H1: B50 omits more hidden-state and K/V projection rows, especially in layers 2–5. H2: it reduces measured paper-compatible prefill latency. H3: it reduces complete policy-call latency. H4: success remains practically comparable on the 36-scenario regression matrix. H5: added reuse does not cause concerning K/V error or action deviation.

## Arms and frozen settings

The control is unmodified V2-E3-Gripper. The sole treatment is KEEP-B50, which expands V2's eligible reuse prefix at zero-based layer 2 by half of the eligible positions V2 would process there. Both use the same four suites, 12 task identities, 36 task/state pairs, seed 7, ten settling actions, suite-specific horizons and matching checkpoint/decoder/runtime. Each arm runs each episode from an independently reset initial state, with balanced interleaved arm order. Cache trajectories are not shared between arms.

Frozen mechanisms include model checkpoints, E3 threshold and query manifest, gripper detector/protection/fallback, relevance ranking, 1x1 logical patch positions, attention-entropy schedule generation, VLA-Cache storage/lifecycle, SDPA/backend, and action decoding. No KEEP-A persistence ordering is inherited. No other treatment levels are run.

## Exact layer-2 set definition

Let `C` be the ordered positions returned by the unchanged V2 semantic + gripper + task-relevance selector. At the layer-2 pruning boundary, the pinned VLA-Cache implementation computes
`r2 = max(1, int(native_schedule[2] * len(C)))`.
`R2 = C[:r2]` is the set V2 would reuse and `A2 = C[r2:]` is the remaining eligible set. KEEP-B50 adds `floor(0.50 * len(A2))` positions, in original V2 order. Thus `B50_R2 = C[:r2 + floor(0.50*(len(C)-r2))]`. If `C` is empty, existing V2 full-refresh behavior applies. At layer 2 all other positions are processed. Layers 0 and 1 remain dense.

The existing Llama pruning code performs nested prefix reuse at boundaries `[2, 6, 9, 11]`. Later schedules are recomputed from that decision's actual attention exactly as in V2. When a later native target is smaller than the already selected prefix, the inherited implementation retains the prior set. We will record native targets and realized counts separately. We will not freeze or replay historical V2 schedules across divergent cache states.

## Timing interpretation and apparent contradiction

MEM-03 B50 results describe retrospective hidden-state-row and feature-drift counterfactuals. They are not measured K/V projection savings, wall-clock acceleration, or policy success. KEEP-A further showed that changed cache contents can change adaptive schedules. Therefore the comparison uses a contemporaneous V2 control and reports (a) direct B50 layer-2 admissions, (b) later schedule-induced differences, (c) actual omitted rows, and (d) measured latency independently. Any additional omitted work without measured latency improvement is not called a speedup.

## Scope and sample budget

Closed loop: exactly 36 scenarios × 2 arms = **72 new episodes**. The exact manifest is the V2-GEN-01 manifest referenced by KEEP-A's selection record and will be copied with its SHA-256. Correctness adds structural tests, B0 same-input equivalence, a live one-bootstrap plus consecutive-selective smoke for both B0/B50, and a bounded matched-input diagnostic. Reliability references are deterministic samples from the 36 scenario trajectories, taken at bootstrap, an early selective decision, and a later selective decision where available, for both arms. Reference calls are outside production timing and use independent full-refresh state. All actual calls and exclusions will be counted in RUN history and the manifest.

## Validation and decision gates

Before closed loop, B0 must match unmodified V2 at candidate order, per-layer schedule and masks, absolute positions, outgoing K/V and attention state, action tokens/actions, and consecutive-decision behavior. B50 must demonstrate expanded layer-2 admissions, dense layers 0–1, nested retention, real hidden/K/V projection-row omission, and valid source/cache state for bootstrap, empty/populated sets, all-protected positions and fallback. A failure stops expensive episodes until fixed and revalidated. Independent validation checks B0 and B50 traces and metric accounting.

Promising requires measurable prefill and complete policy latency reduction with unchanged/improved success and no concerning reliability. Potentially acceptable permits a measured latency benefit and at most one net lost success out of 36, with suite and reliability review. Inconclusive means savings without convincing latency or broad uncertainty. Negative means material success loss, unacceptable K/V/action behavior, or no practical latency benefit. These are development-stage criteria, not formal noninferiority claims. Do not promote B50 automatically.

## Runtime and publication

Reuse the established `trackb-v1-coco-object-20261126` container and persistent mounts. Check workload/resource availability before GPU runs. Persist logs, episode results, status, history, manifests, and resume commands. GPU-heavy workloads are serialized. Outputs live under `experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/keep_b_01/`. Large raw arrays remain local with hashes and retrieval notes. Publish code and compact validated evidence to the experiment branch after checks.
