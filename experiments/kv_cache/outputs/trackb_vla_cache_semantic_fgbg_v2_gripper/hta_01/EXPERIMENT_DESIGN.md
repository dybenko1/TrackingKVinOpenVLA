# HTA-01 — Fixed Temporal Attention Alternation

- Experiment: HTA-01
- Protocol: THESIS_EXPERIMENT_MANAGEMENT.md v1.1
- Scientific parent: V2 E3-Gripper and the exact 36-scenario manifest published by KEEP-B-01.
- Planned branch: `thesis/trackb-hta-01`
- Control: V2-Control, the existing E3-Gripper selector and cache policy, with manual attention on every complete policy decision.
- Treatment: HTA-N2, identical V2 selector/cache policy with decision-level schedule manual, FlashAttention 2, manual, FlashAttention 2, repeating from manual at each episode reset.

## Hypotheses

H1. Correct FlashAttention 2 execution can coexist with V2 selective token processing and its full-position KV cache. H2. Fixed alternation lowers complete policy-call latency. H3. Success is practically comparable on this regression matrix. H4. Stale relevance/entropy can miss newly relevant patches or change the layer schedule. H5. Prospective visual, semantic, confidence, relevance, robot and cache variables are associated with the need to refresh attention statistics.

The treatment is algorithmically distinct from control because some decisions use stale attention statistics. That freshness change is part of the single fixed-alternation intervention. It will be separated from backend numerical effects with same-input cloned-cache manual references.

## Frozen controls

Both arms use the exact KEEP-B-01 `scenario_manifest.json` (SHA-256 recorded in `CONFIGURATION_LINEAGE.md`), all 36 entries, seed 7, ten settling steps, frozen V2 E3-Gripper checkpoints/prompts/thresholds/preprocessing/action decoding and the V2 layer-adaptive KV lifecycle. No KEEP-A/B/C changes, selector changes, text reuse or extra rollout arms are included. Each arm has 36 episodes, for 72 episodes total. Suite horizons come from the manifest. At most 23,760 policy decisions are possible at full horizons, excluding bounded diagnostic replays.

## Frozen HTA-N2 schedule

At within-episode zero-based decisions 0,2,4,… use manual attention and return new statistics. At 1,3,5,… use FlashAttention 2, do not request or fabricate new attention maps, and return the last valid manual relevance/entropy object unchanged. The selector consumes the incoming object before a manual call, preserving V2's existing one-decision delay. Thus a manual result can be two decision indices old at the next manual decision. Full refresh and detector fallback do not by themselves force manual attention. Any actual exception that requires statistics will be recorded and restart the schedule only if the inherited code truly requires it.

## Relevance staleness sample

Before outcomes are inspected, the treatment runner records up to eight deterministic FlashAttention decisions per episode at the frozen horizon phases 10%, 20%, 30%, 40%, 55%, 65%, 75%, and 85%. This yields at most 288 sampled manual-reference observations over 36 treatment episodes. References run on cloned incoming cache and do not advance the live policy. For each, compare current stale vs manual-reference top-120 ranking, entropy schedule, eligible reuse and actual row implications. When a sampled decision has a following live observation, replay the next decision from a cloned incoming cache using the stale object and the just-generated manual reference object under the same scheduled backend. These counterfactual diagnostics are outside production timing. The sampling density is fixed in source before the outcomes of the full campaign.

## Timing and statistics

Record synchronized complete `get_action` wall time, existing VLA-Cache prefill-loop timer, decode interval, backend per full decision and generated token, actual K/V and hidden rows, candidates/reuse, fallback/refresh counts and statistic ages. Report episode/task/suite results and paired scenario differences. Use a task-cluster bootstrap within suite, retaining all three states per task. Report all per-decision counts and uncertainty. No claim of equivalence follows from a nonsignificant test.

## Gates

1. Runtime/import provenance and device availability verified.
2. Synthetic dense and noncontiguous-query attention tests pass against the pinned manual reference.
3. Profiler evidence confirms FlashAttention 2 CUDA kernels actually execute.
4. Matched model calls from independently restored caches validate full and selective query positions, RoPE, causal visibility, cache ownership, K/V, hidden/logit/action differences and unchanged schedules/masks.
5. Consecutive alternating decisions, episode reset, normal full refresh and forced E3 fallback validate with no state leakage.
6. Only after all correctness gates pass, run the 72 episodes in one detached resumable campaign.

Stop policy execution on any causal-mask, cache or action-path mismatch. If the correct FA2 path needs an unbounded or impractical KV expansion, report that measured blocker and do not substitute another backend.
