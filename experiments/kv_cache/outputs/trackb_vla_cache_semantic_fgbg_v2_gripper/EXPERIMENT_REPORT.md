# V2-E3-Gripper — VLA-Cache + E3 Semantic FG/BG

## Decision

This report compares the frozen V1-E3 arm against the single V2 intervention: frozen S1 gripper keypoint protection. It does not treat a nine-scenario regression benchmark as generalization evidence. Full result/validation summaries are in `summary.json`, `scenario_comparison.csv`, `decision_metrics.csv`, and the matched timing records.

## Design and provenance

The control is historical V1-E3 from parent commit `7897c131ebbbc111066f15b9c27352a8f94f4a9c`. V2 uses the same OpenVLA, E3 epoch-26 weights at threshold 0.475, prompt/query path, DINO block-24 features, previous layer-15 attention, upstream VLA-Cache task relevance, entropy-adaptive schedule, cache storage/update and action decoding. V2 excludes the detected 3×3 gripper patch region from E3's background candidates before upstream relevance ranking. Invalid detector confidence triggers a full refresh; it is counted in refresh and fallback metrics.

The detector checkpoint SHA-256 is `89c1cda35d59f4bed720c63b76100c969df3650fee22c630a384c0cf07fb255f`; E3 checkpoint SHA-256 is `7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b`. The block-24 hook consumes the native normalized `[1,256,1024]` features already produced in the policy's DINO pass; no second DINO forward is used. Visual patch `p` maps to VLA-Cache language position `p+1`.

## Validation

See `integration_smoke/live_smoke_validation.json` and `fallback_smoke/live_smoke_validation.json`. The smoke verifies exact Fresh/full-refresh decoded-action parity, one native DINO capture per E3 observation, detector-positive 3×3 protection, protected-position exclusion, invalid-confidence full-refresh fallback, and real K/V projection-row omission on selective reuse. The fallback case forces the confidence cutoff only in the smoke harness; production threshold and checkpoint remain frozen. CPU/patch tests are recorded in `logs/unit_tests.log`.

## Closed-loop regression results

| Arm | Success | Mean decisions | Candidate reuse coverage incl. refresh | Actual K/V projection-row reuse | Scenario-weighted policy latency (ms) | Median / P95 pooled latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| V0-Fresh | 7/9 | 137.2 | 0.0% | 0.0% | 1014.2 | 976.7 / 1032.5 |
| V0-Cache | 7/9 | 138.2 | 32.6% | 24.3% | 916.8 | 913.2 / 963.2 |
| V1-E3 | 6/9 | 155.3 | 46.3% | 34.8% | 919.0 | 908.2 / 924.7 |
| V2-E3-Gripper | 7/9 | 140.1 | 46.4% | 34.8% | 917.3 | 916.1 / 929.1 |

V2 detector valid on 1261/1261 recorded decisions (100.0%); 0 decisions used full-refresh fallback. Mean detector protected patches: 9.00.

Per-scenario success, decisions and latency are paired in `scenario_comparison.csv`. The parent baseline source is preserved at `../trackb_vla_cache_semantic_fgbg/` and was not rerun as part of T4. Changes in this benchmark are associations across seeded task/state scenarios, not a causal guarantee about specific failures.
Compared with historical V1-E3, V2 succeeded in 2 scenarios V1 failed and failed in 1 scenarios V1 succeeded. Net success moved from 6/9 to 7/9, equal to Fresh's 7/9 count. These trajectory-level differences are associations, not causal attributions.

## Matched saved-observation latency

T2 uses four distinct consecutive saved policy RGB observations from each of the nine existing S1 task/state episodes (36 paired observations). Cache arms use a newly rebuilt full-refresh anchor and carry the returned K/V through the next three distinct images. A separate same-image check reconstructs an anchor before the reuse call. Warmups are excluded; arm order rotates. No new simulator trajectories are generated.

| Arm | Aged replay full refresh mean / median / P95 | Aged replay reuse mean / median / P95 | Same-image reuse mean / median / P95 |
|---|---:|---:|---:|
| V0-Fresh | 960.3 / 959.1 / 969.1 | — | — |
| V0-Cache | 964.0 / 958.9 / 983.0 | 934.4 / 931.1 / 942.7 | 934.1 / 933.6 / 938.0 |
| V1-E3 | 964.5 / 960.6 / 980.7 | 917.0 / 914.0 / 940.8 | 910.4 / 909.6 / 916.0 |
| V2-E3-Gripper | 967.3 / 962.3 / 989.4 | 918.4 / 915.3 / 924.5 | 913.0 / 912.7 / 917.5 |

Paired, scenario-clustered latency differences versus Fresh and 95% intervals are in `summary.json`. Latency is synchronized observation-to-action wall time inside the policy call; simulator stepping and episode file writes are outside that interval. Projection-row omission is a mechanism measurement, not an acceleration claim.

Direct T2 intervention comparison: V2 minus V1 latency is 1.67 ms on aged replay (95% scenario-clustered CI -5.83 to 9.17) and 2.58 ms on rebuilt same-image reuse (CI 0.70 to 4.47). The detector adds about 1.51 ms per observation. These matched-call results isolate the intervention more closely than historical episode means.

Historical latency audit: 4 parent decision calls exceeded 3 s across Fresh/V0-Cache/V1-E3. This includes Fresh Task 4/state 1 at 44.25 s and V1-E3 Task 5/state 2 at 8.42 s; all are retained. Component timing fields for these extremes are unavailable, so they cannot be attributed to selector overhead. See `historical_latency_audit.json`.

## Protection, reuse and compute costs

V2 full-refresh decisions: 9; selective decisions: 1252. Mean candidate reuse coverage across all decisions: 46.4%. Actual K/V projection rows omitted: 1,015,154; denominator fraction at official pruning layers: 34.8%. Detector mean latency: 1.52 ms; E3 score/copy mean: 1.85 ms; task-relevance mean: 2.45 ms. Peak CUDA allocation: 16189092352 bytes.

VLA-Cache does not expose per-token source steps in this inherited implementation, so per-token age distribution is unavailable and is not inferred from cache decision counts.

## Limitations and decision status

This is the fixed nine-scenario LIBERO Spatial regression set. Historical V0/V1 trajectories were not rerun and should not be treated as identical trajectories. The matched T2 protocol supplies paired identical RGB/prompt inputs and fresh cache anchors but does not restore historical K/V tensors. Jetson timing varies with shared workloads; all valid samples and outliers are retained. See `RUN_STATUS.json`, `RUN_HISTORY.jsonl`, `runtime_manifest.json`, and logs for exact commands and provenance.

**Status:** completed measurements are available; acceptance remains pending scientific review of the success/reuse/latency trade-off. A useful result requires both improved or acceptable task preservation and measured latency benefit; fewer tokens alone are insufficient.
