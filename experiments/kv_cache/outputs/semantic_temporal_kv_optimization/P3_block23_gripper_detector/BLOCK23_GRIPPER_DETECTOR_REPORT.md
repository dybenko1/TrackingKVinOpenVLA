# P3 — Native block-23 gripper detector

**Status:** `complete`; predeclared closed-loop acceptance gate: **passed**.

The detector head uses native frozen OpenVLA block-23 features captured from the ordinary visual pass. It does not add a second DINO forward or modify policy weights.

## Demonstration-disjoint held-out comparison

| Metric | Original E3 block-24 detector | Native block-23 detector |
|---|---:|---:|
| Mean center error (px) | 2.0921874046325684 | 1.9097169637680054 |
| Median center error (px) | 1.4863873720169067 | 1.247459888458252 |
| P95 center error (px) | 6.097703456878662 | 5.566213130950928 |
| Exact-patch accuracy | 0.8218085106382979 | 0.8417553191489362 |
| Within-one-patch accuracy | 1.0 | 1.0 |
| Accepted detection rate | 1.0 | 1.0 |

- New detector: 264705 parameters, 1063752 bytes.
- P3 held-out row count: 752; demo-disjoint split: True.
- Closed-loop gate: `{'maximum_median_error_px': 3.4863873720169067, 'maximum_p95_error_px': 11.097703456878662, 'minimum_heldout_detection_rate': 0.95, 'minimum_heldout_within_one_patch_accuracy': 0.97}`.
- If the gate passed, the matched nine-scenario detector-swap report is in `policy_swap/BLOCK23_DETECTOR_SWAP_REPORT.md`.
- If the gate failed, no unnecessary detector-swap policy matrix was run.
- The dataset provides point centers rather than pixel masks; area coverage is unavailable.
- Results assess this detector split only and do not establish task-disjoint generalization.
