# VLA-Cache with E3 Semantic FG/BG Selection

## Experimental setup

Three matched conditions were run on LIBERO Spatial tasks 4, 5 and 7, initial states 0–2, seed 7, 10 settling steps and a 220-decision horizon. V0-Fresh disables cache reuse; V0-Cache uses the pinned official static-patch selector; V1-E3 replaces only that initial candidate selector with frozen E3 Expanded Global RAW epoch 26 at probability threshold 0.475. Both cache arms retain official previous-attention task relevance, entropy-adaptive layer scheduling, cache handling and transformer execution.

The E3 checkpoint SHA-256 is `7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4`. Official VLA-Cache source is `a4909880573868dee2769343d52e793c0341678b`; its Transformers fork is `2302fce58afa3a4f8461625b1394f9e9c8a7f1ea`.

## Closed-loop results

| Condition | Success | Mean decisions (scenario-weighted) | Candidate reuse coverage | Measured K/V projection-row reuse at pruning layers | Mean policy latency (scenario-weighted, ms) |
|---|---:|---:|---:|---:|---:|
| V0-Fresh | 7/9 | 137.2 | 0.0% | 0.0% | 1014.2 |
| V0-Cache | 7/9 | 138.2 | 32.6% | 24.3% | 916.8 |
| V1-E3 | 6/9 | 155.3 | 46.3% | 34.8% | 919.0 |

The scenario-weighted mean policy latency fell by 9.6% for V0-Cache and 9.4% for V1-E3 relative to Fresh on this matched nine-scenario regression set. V1-E3 was 0.2% slower than V0-Cache on this statistic, while succeeding in one fewer scenario. These are measured policy-call latency differences, not proof that the additional E3 reuse caused an end-to-end speedup.

### Scenario outcomes

| Task / initial state | V0-Fresh | V0-Cache | V1-E3 | Fresh → E3 |
|---|---:|---:|---:|---|
| 4 / 0 | success | success | success | same |
| 4 / 1 | failure | failure | failure | same |
| 4 / 2 | success | success | success | same |
| 5 / 0 | success | success | success | same |
| 5 / 1 | success | success | success | same |
| 5 / 2 | success | success | success | same |
| 7 / 0 | success | success | success | same |
| 7 / 1 | failure | success | failure | same |
| 7 / 2 | success | failure | failure | regressed |

Candidate reuse is distinct from K/V projection rows actually omitted. The latter is computed from hooked K and V inputs at the official pruning layers only; it is not whole-model compute savings. Full-refresh decisions contribute zero candidate reuse in the denominator.

## Synchronized fixed-input latency

The fixed-image experiment interleaves the three arms with rotating order after two warmup rounds. The first policy call for a cache arm is classified as full refresh; subsequent repeated-image calls are reuse decisions.

| Condition | All calls mean / median / P95 ms | Full refresh mean ms | Reuse mean ms |
|---|---:|---:|---:|
| V0-Fresh | 989.5 / 989.0 / 999.3 | 989.5218943226306 | — |
| V0-Cache | 965.2 / 959.2 / 990.1 | — | 965.2200343844015 |
| V1-E3 | 944.0 / 938.8 / 968.9 | — | 943.988026905572 |

## Runtime notes and limitations

The validated runtime used Jetson AGX Orin, PyTorch 2.6.0, Transformers 4.47.0, tokenizers 0.21.0, and SDPA. OpenVLA warns that its training environment expected Transformers 4.40.1 and tokenizers 0.19.1; this experiment uses the pinned VLA-Cache fork required for its pruning implementation. The fork falls back from SDPA to manual attention when requesting attentions. Timing comparisons include this same attention-output requirement in each arm and must be interpreted as implementation/runtime measurements, not isolated kernel speedups.

A single saved-image live smoke verified exact decoded-action equality between Fresh and the E3 full refresh and measured actual K/V projection-row reductions in reuse. Closed-loop results are a nine-scenario regression benchmark, not an independent generalization test. Shared Jetson workloads can affect wall time; use per-scenario and interleaved fixed-input distributions rather than claiming speedup from token counts alone.

The interleaved fixed-input run used two warm-up rounds, both excluded from timing. For V0-Cache and V1-E3, the first warm-up call was the full refresh; consequently the reported timed samples for those arms are reuse calls only. Fresh timed samples are full calls. This fixed-input section is therefore an exact-image Fresh-versus-reuse comparison, not a matched full-refresh comparison; no cache-arm full-refresh latency is claimed from it. The scenario-weighted closed-loop means above include each arm's actual mix of refresh and reuse decisions.

V1-E3 increased candidate reuse coverage by 13.6 percentage points and measured K/V projection-row reuse at the pruning layers by 10.5 points over V0-Cache, but did not improve scenario-weighted policy latency over V0-Cache and had one fewer success. This supports the expected distinction between more selected reusable patches and lower end-to-end inference time.

The first V0-Fresh launch encountered a runner-local NumPy import error, and rollout video output initially lacked a writable directory. Both were repaired without changing model, task, or selector settings. The failed startup attempts are preserved in the condition logs; only completed episode rows contribute to the tables.

## Artifacts

- `RUN_STATUS.json` — persistent run state and restart instructions.
- `summary.json`, `configuration_summary.csv`, `scenario_results.csv`, `decision_metrics.csv` — machine-readable results.
- `runtime_smoke/live_smoke_validation.json` — saved-image integration gate.
- `matched_latency/fixed_input_interleaved_latency.json` — interleaved fixed-input measurements.
- `logs/` and `conditions/` — durable execution logs and condition-level episode files.
