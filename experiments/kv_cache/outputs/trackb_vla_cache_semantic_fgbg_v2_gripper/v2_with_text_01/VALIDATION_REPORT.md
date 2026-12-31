# V2-WITH-TEXT-01 validation report

## Gates passed before closed-loop launch

### CPU integrity

`test_text_kv_reuse.py` passed all five tests in the established container. The tests cover suffix capture and actual row skipping, the fixed refresh schedule, BOS/patch/text position mapping, single-token action decode bypass, and fallback refresh-cycle restart.

### V2 control parity

The independent two-decision V2-Control replay from KEEP-B infrastructure passed on `libero_spatial`, task 9, initial state 13. For both observations the replay used an independently cloned incoming cache and verified exact actions, generated action token IDs, E3 semantic and gripper masks, candidate/reuse positions, visual-layer schedule, Q/K/V projection row counts, outgoing K/V and previous-attention state. Source artifacts are the validation records retained under the experiment's `validation_action_control` path. This is instrumentation parity, not a text-reuse treatment result.

### Text-reuse projection and cache validation

Six-decision CUDA smokes completed for L5, L10 and L20 in `validation_cycle`. They showed refresh at decisions 0 and 5, reuse at decisions 1–4, actual K and V projection omission only in the selected layer range, Q remaining active, valid absolute RoPE positions, and the V2 selector/task-relevance path still operational. L5 skipped 30 K rows and 30 V rows per selected layer on each reuse decision, for 150 K plus 150 V rows across five selected layers. L10 and L20 observed the corresponding 300+300 and 600+600 row counts per reuse decision. No text reuse is applied to generated one-token action decoding.

The newest L5 cache-guard smoke at `validation_cache_guard/libero_spatial/V2-with-text-L5/episodes/9_13.json` passed with decision 0 refreshed and decision 1 reused source 0 at age 1. It recorded 150 K and 150 V rows omitted, plus active non-text projection rows and position-row checks.

### Matched diagnostic counterfactual

The two-decision diagnostic smoke at `validation_diag_smoke4/libero_spatial/V2-with-text-L5/episodes/9_13.json` passed. At age 0 and age 1, the fresh-text counterfactual used a deep copy of the exact incoming V2 cache. Continuous action error was 0, generated action token IDs matched exactly, and the incoming clone remained unchanged. On the age-1 production decision, the episode record retained the actual primary path as a non-refresh with source age 1 and 150 K plus 150 V projection rows skipped. Counterfactual inference ran after primary timing and is reported separately.

Diagnostic outputs compare raw pre-RoPE K/V projection values for the current text hidden rows against the cached source. DINO block-24 sequence capture is passive on the existing single vision forward. Feature normalization and transfer are deferred until after synchronized policy timing. The frozen diagnostic plan selects five manifest-order episode identities per suite, round-robin across the suite's three task identities, and samples each selected episode at decisions/source ages 0–4 for each of L5, L10 and L20. This yields 60 selected episode-arm pairs and 300 potential observation samples. It does not use episode outcomes to select samples.

## Runtime facts

- Container: `trackb-v1-coco-object-20261126`, Docker restart policy `unless-stopped`.
- GPU: NVIDIA Orin; PyTorch CUDA reports available.
- PyTorch: 2.6.0+cu128.
- Runtime Transformers: 4.47.0 from the pinned local source; tokenizers 0.21.0. The model loader warns that upstream OpenVLA declared 4.40.1/0.19.1. This is the existing validated container runtime and no environment mutation was made.
- Attention: eager/manual `LlamaAttention`, as required. No SDPA or FlashAttention 2 path is selected.
- All four suite checkpoint snapshots, E3 epoch-26 checkpoint and frozen gripper checkpoint passed path/integrity preflight.

## Gate result

The bounded tests validate actual text K and V projection skipping and the new diagnostic state isolation. The fixed 144-episode campaign can proceed. These checks do not establish a latency benefit or behavioral preservation; those are outcomes of the full matched run.
