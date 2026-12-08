# Agent 1 — Fresh Latency Discrepancy: Evidence Audit

## Status

This is an evidence-first audit, not a completed causal benchmark. Existing values show a large discrepancy, but the historical and contemporary timing contracts have not been proven equivalent. No GPU measurements were run by this workstream.

## Observed values

| Source | Fresh mean | Evidence scope |
|---|---:|---|
| Historical Fresh | ~1,408 ms | Prior reported run; source timer boundary/runtime manifest still needs locating |
| P4 Fresh | 1,416.24 ms | Prior report; exact timer boundary still needs source confirmation |
| Phase A Fresh source | 1,400.157 ms | Same-image Fresh reference call for saved-observation selective comparisons |
| Phase B B0 Fresh | 853.166 ms | 1,150 synchronized policy decisions in nine live episodes |

The raw Phase A recheck stores one Fresh call per saved observation and reuses that denominator across three selective repeats and four modes. The Phase B B0 value is averaged over live policy decisions. The apparent difference is approximately 547 ms, but that subtraction is not yet a valid estimate of a code-path speedup.

## Confirmed from source and artifacts

- Phase A's report describes a bounded saved-observation precision follow-up. `phase_a_precision.py` loads saved policy RGB and masks, creates one same-observation Fresh source, then times selective modes. The CSV confirms its Fresh value is constant across the repeated mode rows for a given observation. The imported Stage 4A `_policy_call` synchronizes CUDA immediately before and after `capture_prediction`.
- Phase B's `fast_policy_call_with_ids()` synchronizes CUDA before starting its wall timer and after action decoding. The measured call includes `prepare_inputs`, one `predict_action`/`generate` path, captured action IDs, action decoding, and cache checks. Simulator stepping is outside this policy timer.
- Phase B wraps exactly one `generate` call to capture the generated IDs; this is not evidence of an additional model generation pass.
- The Phase B component profile explicitly labels component timings as non-additive to end-to-end latency.
- Phase B uses the same contemporary Fresh arm as its B1/B2/B3 execution matrix; therefore 853 ms is a valid within-Phase-B reference, subject to that run's shared hardware/runtime conditions.

## Not yet established

The inspected material does not establish that Phase A and Phase B used identical code paths, preprocessing boundary, model/runtime revisions, timer scope, warmup state, GPU clocks/thermal conditions, or diagnostic hooks. Both timers synchronize at their boundaries, but Phase A times Stage 4A `capture_prediction` while Phase B uses the Level-1 single-generate capture helper. A similar label (“policy latency”) alone does not make them comparable.

No evidence yet attributes a measured portion of the 547 ms to preprocessing, vision, prefill, decoding, synchronization, instrumentation, or hardware state. Those remain hypotheses until a matched run isolates them.

## Minimum decisive follow-up

The local execution environment reported no Docker permission (`/var/run/docker.sock`) and local NVIDIA initialization failed (NvRm/Nvmap). Therefore a matched run cannot be responsibly scheduled from this session. On the authorized Jetson container, run both actual Fresh implementations on the same 36 saved observations, same checkpoint/prompt/processor/BF16 runtime, randomized order, excluded warmups, and synchronized timer boundaries. Record per-call start/end definitions and repeat count. Keep GPU exclusive during measurement.

## Conclusion

The 1.4 s and 0.853 s figures are currently **not demonstrated to be comparable**. Phase B's lower value is a measured contemporary result, not proof that OpenVLA became 547 ms faster. The discrepancy's causal explanation remains unresolved pending matched execution-path timing.
