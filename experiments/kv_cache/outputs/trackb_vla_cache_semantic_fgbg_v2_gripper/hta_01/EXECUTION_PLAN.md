# HTA-01 execution plan and live state

## Frozen arms

- **HTA-Control** is the inherited V2-E3-Gripper selector and cache lifecycle with manual attention on every complete policy decision.
- **HTA-N2** is the same policy and cache lifecycle, with complete-decision attention backend order manual, FA2, manual, FA2 from episode reset. A FA2 decision carries the most recent valid manual attention object forward unchanged.
- The manifest contains 36 fixed scenario identities (9 in each of Spatial, Object, Goal, and LIBERO-10). Both arms run every identity, for 72 closed-loop episodes total. One CUDA job runs at a time. Within suites, arm execution order is counterbalanced. The same model checkpoint, seed 7, ten settling steps, preprocessing and suite horizon are used within each pair.

## Existing code reused

- `v2_gen_01/gen01_runner.py` as the source for episode initialization, checkpoint selection, V2/E3/gripper selector and durable result semantics.
- `integration.py` and V2-MEM-01/02 passive observers for feature capture, semantic/gripper masks, layer schedule, attention history, ages and drift.
- Pinned VLA-Cache `get_vla_action`, `OpenVLAForActionPrediction.predict_action`, and VLA-Cache attention-pruning loop. An instance-local predict wrapper suppresses attention output only for FA2 decisions and passes the previous valid attention statistics unchanged.
- `vla_cache_utils.py` selection, attention aggregation and schedule functions remain authoritative.
- New source is isolated under `experiments/kv_cache/experiments/vla_cache_semantic_fgbg/hta_01/`.

## Attention correctness implementation

VLA-Cache prunes query rows to non-contiguous absolute `cache_position`s while retaining full-prefix K/V. Ordinary FA2 causal masking is not correct for this layout. The implementation groups retained query positions into contiguous runs. For each run ending at absolute position `b`, it passes the run's Q rows and K/V prefix through `b` to FA2 with causal mode enabled. RoPE and cache positions remain the original absolute positions. Unsupported batch/padding/layout cases fail closed. FA2 does not return attention maps, so treatment decisions return the previously validated manual relevance/entropy object without recomputing or fabricating it.

## Pre-rollout evidence

- Four CPU and CUDA dispatch tests passed, including a sparse-position causal comparison against the pinned manual reference.
- Two live OpenVLA four-decision parity checks passed: Spatial task 9/state 13 and Object task 3/state 10. Each covered manual/FA2/manual/FA2 and compared every FA2 decision with a manual replay from an independently restored incoming cache.
- Across all four bounded FA2 smoke decisions: action tokens and decoded actions matched exactly; semantic and selector masks, top-120 task relevance, layer schedule, absolute positions, and per-layer projection row selection matched exactly. K/V and decoder/logit outputs passed the predeclared distributional BF16 gates. The Object second-suite check reported K/V relative L2 about 0.0064 and hidden mean absolute error about 0.0432.
- Broader same-input manual-reference samples during the campaign have exposed action-token differences on some observations despite matching selectors and BF16 K/V/logit tolerances. This is recorded as a numerical backend effect, not treated as an unobserved parity guarantee. The original experiment requires numerical tolerances for decoded actions, so exact token identity is a diagnostic, not a post-hoc stop rule. Current partial results are in `ATTENTION_BACKEND_VALIDATION.md`; final all-suite statistics remain pending.
- A startup configuration defect initially pointed LIBERO to an absent config directory, which caused its first-run prompt. No episode was completed in that attempt. The runner and supervisor now point to an existing LIBERO config. Import and suite lookup were verified noninteractively, and the campaign has been restarted.

## Diagnostics and sampling

On HTA-N2, the runner records up to eight deterministic FA2 reference samples per scenario at the frozen horizon phases 10%, 20%, 30%, 40%, 55%, 65%, 75%, and 85%. The bounded same-observation manual replay uses cloned incoming caches and is outside production-call latency. When a next observation exists, paired cloned-cache counterfactual replays compare use of stale versus just-refreshed manual statistics. Results are saved with compact arrays under `attention_references/`. These references do not advance or modify live cache state.

## Persistence and restart

The host-side supervisor runs in detached tmux session `hta01`. Its stdout/stderr is in `logs/supervisor.log`, with a separate log per suite/arm. It writes `RUN_STATUS.json` and appends `RUN_HISTORY.jsonl`. Each runner writes an atomic per-episode JSON and detailed passive artifacts. On restart the runner skips only complete episode records with matching suite and arm; the supervisor retries a failed suite/arm job up to three times. GPU jobs are serialized.

## Current execution

See `RUN_STATUS.json` and `RUN_HISTORY.jsonl` for live counts. The campaign was relaunched after correcting the LIBERO configuration path. No results should be interpreted until all 72 episodes and analyses finish. No latency gain is presumed; FA2's contiguous-run dispatch can incur substantial launch and prefix-copy overhead.
