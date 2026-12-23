# KEEP architectural specification from MEM-03

This is the implementation specification proposed for the next assigned phase, derived from retrospective MEM-03 evidence. It does not implement a runtime cache and does not authorize an unvalidated configuration.

## Common parent and tensor layout

- Parent: frozen V2-E3-Gripper OpenVLA, 32 decoder layers, validated policy/preprocessing/checkpoint and action decoder. Preserve all model weights and normal attention semantics.
- Visual grid: 16×16 = 256 positions, original row-major order. Per-layer K/V keep their native batch/head/position/head-dimension layout; action-token cache positions are never reusable visual memory.
- Track per-position source decision, validity, age, semantic category, eligible-background streak, and protection reasons, with independent source metadata for each layer. Preserve absolute KV positions and full absolute key context.
- Keep individual logical K/V entries; MEM-03 does not change physical storage or claim memory-capacity reduction.

## KEEP-A — equal compute, changed membership

**Parent/intervention.** Inherit V2-E3-Gripper; change which eligible tokens occupy each original V2 reuse budget. The frozen MEM-03A calibration rule chose S=1. Current eligibility is enough for candidacy; longer streak is a priority, not a minimum age.
**Selection.** Recompute current E3 foreground and gripper protections; use the causally available task-relevance mask. Eligible means known semantic background, not gripper-protected, and not task-relevance-protected. Mandatory foreground, gripper, and relevant tokens are always recomputed. Candidate order is static eligible first, then longer eligible-background persistence, then lower absolute row-major token index. Preserve each V2 integer reuse count at every boundary.
**Schedule/lifecycle.** Keep layers 0 and 1 dense. At inherited V2 pruning indices 2, 6, 9, and 11, apply original budgets. Reused positions retain their last K/V and source decision; recomputed positions update source and K/V to the current decision. Reset cache/source at episode start, full refresh, invalid layout/state, or recorded full-refresh fallback. Unknown observations do not advance eligible streaks. Cache refresh alone need not erase known semantic history.
**Granularity and overhead.** Use 1×1 patch management (256 units); MEM-03B found coarser grouping causes stable-member invalidations and no measured physical benefit. Track per-patch state plus per-layer source indices and measure actual metadata reads/writes. KEEP-A preserves V2 processed counts, so it offers no transformer-row savings; its hypothesis is better reuse membership at approximately equal compute.
**Passive diagnostics and tests.** Record category/protection, rank, selected absolute positions, source steps/ages, per-layer processed lengths, DINO drift, sampled measured K/V errors only at actual reference layers, and action deviation. Test exact V2 budgets, no protected omission, correct source age/reset/fallback, absolute-position parity, dense-project-then-substitute K/V agreement, fresh action/logit parity, and no cache alias mutation. Compare task success, completion steps, actual K/V error, latency, and rows in matched evaluation.
**Question.** Can persistence-prioritized selection improve reusable membership without increasing transformer compute? MEM-03 only measures offline membership and drift exposure.

## KEEP-B — incremental early-layer admission

**Parent/intervention.** Inherit KEEP-A and admit persistent eligible-background positions still processed by KEEP-A at layer 2. The frozen calibration rule selected **B50** from B∈{0,25,50,75,100}% using task-equal mean of episode retained-row source-drift P95 no higher than KEEP-A. This is provisional, not a reliability guarantee.
**Candidate/budget.** Finish KEEP-A first. Let M be valid persistent eligible layer-2 positions still processed under KEEP-A; admit floor(B×M), with no duplicates. Preserve all KEEP-A reuse at layer 2. At later boundaries retain prior omissions, preserve KEEP-A target reuse where nesting allows, fill by KEEP-A priority, expand only as required for nesting, and cap by valid candidates. Enforce R2⊆R6⊆R9⊆R11; keep layers 0–1 dense. B0 exactly matches KEEP-A; B100 admits all remaining valid layer-2 candidates.
**Accounting.** Calculate ΔRows per transformer layer from actual processed lengths. Report K and V projection rows separately; never add them as hidden-state savings. A layer-2 membership increase is not multiplied across all later layers. Record budget expansion, substitution, admission, absolute position, source age, and DINO drift. Preserve full absolute attention context and inherited decoder materialization order.
**Tests/question.** Verify B0 identity, B100 completeness, monotonic admissions, nested masks, protection, no discarded hidden state reintroduced, and independent source histories. Compare dense/selective K/V and action parity, real latency, and task outcomes. Can early admission save compute without unacceptable task degradation? Offline drift and theoretical FLOPs cannot answer.

## KEEP-C — relevance and schedule-statistic recycling

**Parent/intervention.** Inherit validated KEEP-B. Recycle relevance and adaptive scheduling statistics only with causal availability. Current semantic and gripper protections remain every decision. MEM-03 tested N∈{1,2,3,5,10}; recommend N=1 initially because it exactly reproduces recorded V2 and is the only calibration interval with zero missed current-relevance eligible patches. Longer N is not approved by this offline result.
**Causal lifecycle.** Statistics produced at prefill t may first influence selection at t+1. For N=2, the previous collected values are used for two decisions before collection. Full refresh, invalid detection, missing attention, missing schedule, and episode reset are explicit events. Never substitute zero or future schedule values. Relevance and scheduling availability are modeled separately.
**Runtime feasibility.** Preserve normal SDPA outputs. Measure whether query/key statistics can be observed from assembled Q/K without redundant projections and whether collection can be skipped given query rows, masks, full key context, and backend output needs. Measure collection, selector, transfer/sync, cache update, end-to-end latency, and success; MEM-03 provides no timing claim.
**Question.** Can less frequent collection reduce actual overhead while preserving behavior? MEM-03 measures frozen-input exposure only.

## Shared implementation/evaluation gates

1. Reconstruct V2 candidate membership, integer budgets, boundary convention, and supported decisions exactly. 2. Test mask nesting, mandatory protection, refresh/fallback, and episode reset. 3. Preserve absolute positions and full KV context. 4. Verify actual K/V projection skipping and dense-project-then-substitute numerical parity. 5. Verify fresh action/logit parity. 6. Verify every reused source and no promotion of reused entries. 7. Compare task success/completion with matched Fresh and V2, disclosing the benchmark is not an untouched holdout. 8. Measure end-to-end latency against contemporary Fresh. 9. Keep source age, feature drift, sampled KV error, and action deviation passive; do not add drift refresh, asymmetric correction, maximum lifetime, multi-hop relevance, or physical grouped storage in the initial KEEP implementation.

## Evidence references

- [MEM-03A static/dynamic classification](STATIC_DYNAMIC_CLASSIFICATION.md)
- [MEM-03B granularity](MEMORY_GRANULARITY_REPORT.md)
- [MEM-03C early-layer opportunity](EARLY_LAYER_REUSE_OPPORTUNITY.md)
- [MEM-03D relevance/schedule recycling](RELEVANCE_ENTROPY_RECYCLING.md)
