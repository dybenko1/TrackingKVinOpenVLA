# HTA-01 implementation differences

## Production-path changes, isolated to this experiment

1. Added `attention_dispatch.py`, which swaps the per-layer attention call for an explicitly causal FA2 implementation only while the treatment's decision-scoped context is active. It supports the pinned model's unpadded batch-one path and groups retained absolute query positions into contiguous runs. It does not change selection, K/V storage, cache ownership, RoPE, positions, or the model checkpoint.
2. Added `hta_runner.py`, a copy/adaptation of the V2-GEN runner that preserves the V2-E3-Gripper selector and layer/cache policy. The treatment alternates the backend by whole policy decision. An instance-local `predict_action` wrapper requests no attention weights on FA2 and returns the latest actual manual attention/entropy object unchanged.
3. Added passive counters and output capture for backend, per-layer processed/projection rows, semantic/gripper/relevance selections, source ages, action confidence, and bounded cloned-cache manual-reference replays.
4. Added `run_campaign.py`, a host-side tmux supervisor that serializes eight suite/arm jobs, retries from atomic episode records, and writes persistent status/history/logs.

## Correctness repair

The first supervisor launch inherited a path to an uninitialized LIBERO config folder and stopped at LIBERO's interactive setup prompt before writing any episode. The worker was stopped, the repository contained an already initialized config at `/opt/openvla/cache/datasets/v2_mem_01/runtime/libero_config`, and the runner/supervisor were updated to use it explicitly. Import and suite enumeration then passed noninteractively. The failed startup produced no episode, policy action, or analysis artifact.

## Unchanged

No standard OpenVLA or VLA-Cache source, model weights, checkpoints, selector thresholds, prompt generation, gripper detector, KV policy, cache lifecycle, action decoding, or simulator settings were modified. Treatment is exactly the manual/FA2 alternation; instrumentation is shared by both arms and its overhead will be reported.
