# V2-LATENCY-01 instrumentation and validation

Read with the three per-arm JSON files in `validation/` and runtime files in `runtime/`. The preflight uses decision 2 of a live task-4/state-0 trajectory. Decision 1 supplies the next image, action and cache. For cache arms, clone the state entering decision 2 before invocation, then repeat the same invocation without the timing hooks using that clone. Compare exact decoded action, semantic and gripper protection where applicable, reusable positions and layer schedule, plus SHA-256 of outgoing K/V and attention tensors. F0 has no cross-decision state. Its empty selector and cache comparisons are vacuous; action equality verifies the instrumentation on that input. Validation calls do not enter the 27-episode data.

## Timing hooks

- Cache arms use the original pinned fork's `LlamaModel.total_cuda_time` delta, which comes from the existing CUDA events and synchronization bracketing the decoder layer loop. F0 uses a CUDA event at layer zero entry and another immediately before the final model normalization. F0 has no in-loop pruning prefix, though the hook placement is an emulation of the fork's interval. All arms also report the hook interval as a sensitivity measurement. In the fork it continues through the inherited post-event synchronization and timing/FLOPs logging before the norm hook, so that column is not a substitute for the native timer. F0 has no corresponding fork logging gap.
- Subsequent decode begins at the CUDA event after the first causal language-model forward. It ends when `generate` returns, so it includes first-token selection and the work needed to emit the remaining six action tokens. It excludes action-bin conversion and unnormalization after generation. This convention keeps first-token selection out of the decoder-loop metric and separately visible as part of the generation tail.
- Historical policy wall starts after a CUDA synchronization just before `get_action` and ends after its completion and the final CUDA synchronization. It includes crop/resize within the policy helper, tokenization, vision, selection, all generation and action unnormalization. Observations are extracted and control gripper normalization is done outside that timer, as in the historical runner.
- Paper-style action frequency counts one action from each complete observation-to-action-ready interval, including observation extraction, complete policy, and gripper postprocessing, excluding simulation. Actual measured loop frequency includes simulator stepping and host gaps between decisions. Neither timing rate uses the paper-prefill reciprocal.
- Hooks record actual projection and layer row shapes. Returned attention shape or cache shape supplies context length, with full prefill length for the official no-cross-decision-cache path. FLOPs count two operations per multiply-accumulate in Q/K/V/O, MLP projections and rectangular attention products using observed rows. They omit LayerNorm, softmax, index operations, copies, vision, vocabulary projection and decode, and are estimates rather than hardware counters.
- The CUDA events are reused for each decision. No per-layer synchronization is introduced. Existing cache-fork synchronization is inherited. Trace fields that require a CPU copy and all JSON serialization are outside the policy timer. The simulator cycle rate includes the gaps caused by metric collection and should not be used to infer deployed robotic controller rate.

## Runtime and launch

The official F0 code is an isolated export at `c8f03f48af692657d3060c19588038c7220e9af9` using the official helper with BF16 and FlashAttention 2 on Transformers 4.49.0. The common `LlamaAttention` class dispatches to `ALL_ATTENTION_FUNCTIONS[config._attn_implementation]` in the loaded source. The only special fallback there is SDPA with attention outputs. The FlashAttention integration calls `_flash_attention_forward`. The cache arms use the established 4.47.0 fork and request attention outputs, with its logged SDPA-to-manual fallback. FlashAttention was not forced on either cache arm.

Resume or start from the authorized Jetson shell:

```bash
docker exec -d trackb-v1-coco-object-20261126 bash -c 'cd /opt/openvla/cache/datasets/v2_latency_01 && /opt/venv/bin/python -B -u run_latency_matrix.py >> supervisor.log 2>&1'
```

The supervisor atomically records complete episodes, rotates the arm order across task blocks, and resumes missing arms/scenarios. No historical episode enters the measurement data. A preflight failure stops the primary matrix.
