# CEO-V2 F0 — Experiment Design

**Status:** F0 reviewed; conditional execution approved; GPU work gated on provenance, validation and exclusive scheduling
**Protocol:** `THESIS_EXPERIMENT_MANAGEMENT.md`, Box file `2641402383725`, version 1.0
**F0 version:** v1 plus versioned amendment `F0_AMENDMENT_1.md`
**Repository branch / reviewed baseline:** `thesis/trackb-dense-grounding-v2` at `c27ebcbcce5f0e03dc178ea364519b723391308b`
**Scope boundary:** no production code, GPU benchmark, GPU smoke test, or interruption of experiments is authorized in F0.

## Research question

Can execution-only changes to cache storage, progressive hidden-state execution, and selector overhead make the existing selective visual K/V reuse path measurably faster end to end on Jetson AGX Orin while preserving its defined behavior and acceptable LIBERO regression performance?

The previous studies demonstrate physical K/V row omission and estimated arithmetic reduction, but not end-to-end acceleration. The target is therefore measured latency with correct cache semantics, not higher reuse or FLOP reduction by itself.

## Stable experiment and configuration IDs

Experiment ID: `CEO-V2`
Protocol revision: `CEO-V2-F0-v1`
Configuration IDs:

| ID | Scope |
|---|---|
| `CEO20-PROV` | Runtime and source provenance gate; establish source-faithful reference if recovery fails. |
| `CEO21-CLEAN-{PLAN,AUDIT,POS,COMBINED}` | Shared execution cleanup: immutable write plan; diagnostic-audit removal; C2 position-readback removal; accepted combination. |
| `CEO22-L1-{COW-SHALLOW,COW-NOBOOT,RETAINED,B3-IP,COMBINED}` | Level 1 storage alternatives; conditional retained-only staging; optimized COW versus in-place. |
| `CEO23-L2-{INDEX,MASK,ROPE,GATHER,COMBINED}` | Level 2 precomputation and redundant-work removal. |
| `CEO24-SEL-{DINO-SHARE,READBACK,ATTN-DEFER,CAPTURE-CONTROL,COMBINED}` | Selector overhead ablations and bounded attention-capture control. |
| `CEO25-{L1-COW,L1-IP,L2-COW,L2-IP}` | Final 2×2 storage × hidden-state comparison. |

Every run gets a unique immutable run ID and records exact source tree, source file hashes, checkpoint hashes, runtime/container digest, input IDs, seed, cache source, arm order, and output hashes. A changed implementation receives a new run ID; historical artifacts are never overwritten.

## Frozen variables

Keep fixed throughout CEO-V2: OpenVLA checkpoint and runtime; E3 Expanded Global RAW epoch-26 projection; threshold 0.475; block-24 gripper detector and 3×3 protection; TR20% from previous-decision assembled layer-15 attention; rolling BG-streak-5; temporal gate disabled; BF16; image preprocessing; action decoding; task/state initialization; simulator settings and policy horizon. Retain all 32 Llama layers and full K/V context. No semantic model training, numerical precision tuning, temporal policy redesign, custom CUDA kernels, vLLM/PagedAttention, or deferred shared OpenVLA improvements.

Controls: `B0 Fresh` contemporary control; `B1 S1` behavioral reference; `B2` provisional engineering reference; `B3` alternative in-place storage; `C2` progressive hidden-state execution. B1 is a behavioral reference, not presumed fastest. The current reported regression tolerance is at least 8/9 successes for efficiency development; full results retain per-scenario behavior and are not a generalization claim.

## Hypotheses and interventions

| Package | Hypothesis | Isolated intervention | Required invariant |
|---|---|---|---|
| CEO‑V2.0 | Runtime discrepancies can be reconciled or bounded before measuring changes. | Recover actual imported modules, code hashes, container/model identity and benchmark provenance. | No performance claim until the measured runtime is tied to source and configuration. |
| CEO‑V2.1 | Redundant plan validation, diagnostic audits, and position readbacks consume avoidable host/synchronization time. | Toggle each cleanup independently, then combine only accepted variants. | Transaction completeness, ownership, commit/rollback, invalidation, and output semantics remain intact. |
| CEO‑V2.2 | Cache snapshot/copy strategy is a major Level 1 cost. | B2 shallow snapshots with explicit ownership; remove bootstrap copies; test retained-only staging only if traces support it; optimize B3 in-place; compare COW/IP. | Fresh rows replace their source; retained rows preserve their exact last source; no aliasing or rollback corruption. |
| CEO‑V2.3 | Repeated row-index/remapping, identical mask construction, invariant RoPE preparation, and late hidden gathers add avoidable Level 2 overhead. | Precompute plans/masks and reuse invariant work; remove only demonstrated redundant gathers; combine accepted changes. | Causality, positions, SDPA semantics, full context and true physical row skipping remain correct. |
| CEO‑V2.4 | DINO preparation and device/host readbacks or early attention materialization add selector cost. | Share exact feature preparation, consolidate readbacks, defer relevance materialization; run capture on/off controls. | Same scores, mask polarity, ranking, ties, refresh decisions, and previous-decision attention source. |
| CEO‑V2.5 | Storage and hidden-state execution may have independent or interacting effects on measured latency. | 2×2 factorial over optimized COW/IP and full/progressive execution. | Same workload and selector; correct cache state; report main effects and interaction without confounding run order. |

## Acceptance / rejection

**Category A (execution-only exact changes):** require exact parity for applicable masks, token positions, cache contents, action token IDs, action values, and next-decision state against the same reference input. Any mismatch rejects the change until diagnosed.

**Category B (numerically sensitive):** predeclare dtype-specific tensor tolerances; report max/mean errors for logits and K/V, action-token greedy margins and action agreement. Run behavioral regression before acceptance. No post-hoc tolerance widening.

**Category C:** algorithmic changes are out of scope and rejected from this experiment.

An individual optimization should improve its affected measured execution scope by at least 1% with paired uncertainty not spanning zero, or have a clearly justified cumulative benefit. Final speedup claims additionally require contemporary matched Fresh comparisons, paired uncertainty, validated cache provenance, acceptable per-scenario behavior, and no material P95 regression. Repeated timings are not independent episodes. Report P50/P95 and per-scenario results. If correctness or behavior fails, stop that arm and preserve logs; do not proceed to its expensive confirmation or closed-loop runs.

## Dependencies and stopping rules

`CEO20-PROV` → T0/T1 shared harness qualification → independent CEO‑V2.1–2.4 ablations → accepted individual candidates → CEO‑V2.5 factorial → finalist T3/T4. Level 1 and Level 2 implementation work can proceed in isolated worktrees after approval, but GPU measurements share a single serialized Jetson queue. T4 closed-loop evaluation runs only for validated finalists. T5 independent evaluation remains deferred. Stop an arm on a parity failure, source-provenance mismatch, cache ownership violation, invalid attention semantics, below-tolerance behavior, resource exhaustion without safe recovery, or contaminated/overwritten inputs. Stop the overall claim if no finalist beats contemporary Fresh on paired end-to-end latency.

## Evidence and present limitations

The existing master report lists B0 Fresh 8/9 at 853.2 ms mean full-policy latency, B2 8/9 at 880.8 ms, B3 8/9 at 968.8 ms, C2 8/9 at 958.5 ms, and B1 9/9 at 990.0 ms. These are closed-loop arms with diverging trajectories. The separate matched manager-only result lists B2 868.97 ms and B3 963.73 ms over 36 observations × five repeats with attention capture disabled. C2 reduced estimated matmul FLOPs by 34.85%, but was not faster than Fresh in the prior matched prefill comparison. The profiler showed repeated index/compaction work but did not attribute a reliable causal production-time budget. These motivate interventions; they do not establish causes.

The current adaptive runner SHA-256 is `ac0f74fdb399911fea9766ee5669e458adef76df1ca27610ce895cea87877e0e`. Git history shows `bdf4665daa5ad0f97aa322fe56ba545a8e778c03f1e9e1cc2f005a7173e2be56` is the exact file SHA at commit `6f8ed7af750c592786392e4bfe2468484e61762f`. This resolves the named hash discrepancy as historical-version provenance, but does not establish which file was imported by every past process. `CEO20-PROV` must still recover per-run imported-module/runtime identity or label the affected prior results accordingly.
