# HTA-01 — Final master report

**State:** complete. All 72 planned episodes (36 paired scenarios × two arms) and final CPU analyses completed. This is a fixed regression benchmark, not an independent generalization evaluation.

## Question and intervention

HTA-Control ran the frozen V2 E3-Gripper runner with manual attention every policy decision. HTA-N2 preserved the same model, selector, cache lifecycle and actions, alternating manual and FlashAttention 2 (FA2) attention by complete decision, starting with manual attention at every episode reset. FA2 decisions reused the last valid manual relevance/entropy statistics. The only experimental intervention was this fixed attention/backend schedule. No checkpoint, production OpenVLA pathway, selector, or KV policy was changed.

## Results

| Arm | Success | Mean decisions | Mean per-scenario policy latency | Reusable visual positions / 256 | Omitted K/V rows |
|---|---:|---:|---:|---:|---:|
| HTA-Control | 29/36 (80.6%) | 198.9 | 1120.7 ms | 115.02 (44.9%) | 33.59% |
| HTA-N2 | 26/36 (72.2%) | 217.4 | 1690.5 ms | 116.15 (45.4%) | 33.88% |

HTA-N2 versus control had 3 scenario wins, 6 losses and 27 ties. Paired mean per-scenario latency increased by 569.85 ms. The task-cluster bootstrap 95% CI was +471.20 to +655.53 ms. Success-rate difference was −8.3 percentage points, with a wide task-cluster bootstrap CI from −22.2 to +8.3 points. That interval does not establish equivalence.

Per-suite success (Control → N2) was Spatial 7/9 → 8/9, Object 8/9 → 7/9, Goal 7/9 → 7/9, and LIBERO-10 7/9 → 4/9. The aggregate result therefore does not show preserved success across suites.

## Hypothesis assessment

- **H1, numerical integration:** supported within the tested sparse causal layouts and declared BF16 distributional tolerances. Selector masks, top-120 relevance, schedules and projected row counts matched in accepted reference comparisons. It is not a claim of exact decoded action identity in every decision.
- **H2, lower latency:** rejected for this implementation and device. FA2 decisions averaged 2335.7 ms versus 991.6 ms for manual decisions and required about 1300.9 FA2 kernel calls per policy decision. Overall paired latency was materially worse.
- **H3, practically comparable success:** not established. HTA-N2 had three fewer successes; the uncertainty interval is broad and cannot support equivalence.
- **H4, stale relevance can change selection:** supported as a diagnostic. Mean top-120 Jaccard was high at 0.962, but the 32-layer schedule changed by a mean 23.63 components. About 0.90 newly relevant positions were still reused on average at sampled FA2 decisions. These are not proven harmful errors.
- **H5, prospective variables associate with refresh need:** partially supported for measured schedule changes, not for action-risk prediction. Feature and candidate turnover statistics associated with changed schedule components. Their rank associations with same-input action L2 deviation were near zero. No operational trigger is validated.

## Scientific interpretation

The sparse FA2 dispatcher can preserve the tested causal and cache semantics, but its fragmented run/prefix execution is computationally expensive on this workload. The actual reuse rate was almost unchanged, so token reuse cannot explain or offset the added backend cost. Stale task-relevance rankings were stable on average, while the adaptive per-layer schedule could still differ substantially. Neither ranking changes nor cloned-cache counterfactual action changes establish that a refresh would improve a real trajectory.

## Limits and reproducibility

The 36 paired scenarios are a regression benchmark. Timing includes the established runtime instrumentation; episode wall time also includes cloned-cache diagnostic replays and is not production latency. One initial supervisor attempt was blocked by an interactive LIBERO setup prompt from a nonexistent configuration path; the path was corrected to the existing config, the bounded import/suite check passed, and all planned episodes later completed without retries or data loss. The execution status and event history are in `RUN_STATUS.json` and `RUN_HISTORY.jsonl`.

Raw per-episode NPZ diagnostics remain local because they total multiple gigabytes. Compact per-decision records, paired summaries, source, tests and figures are published. Retrieval path and checksums are in `ARTIFACT_MANIFEST.json`. See the latency, staleness, predictor and backend validation reports for details.
