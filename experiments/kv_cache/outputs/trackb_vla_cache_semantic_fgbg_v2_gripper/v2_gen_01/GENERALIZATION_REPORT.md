# V2-GEN-01 — Cross-suite cache generalization

## Scope and completion

Completed **600/600 episodes** across **200/200 matched task/state scenarios**. The suite-level sample is 50 scenarios per suite, each run under F0, V0, and V2. The three arms used suite-specific official OpenVLA checkpoints and matching action unnormalization statistics.

| Suite | F0 Original | V0 Cache | V2 E3-Gripper |
|---|---:|---:|---:|
| spatial | 43/50 (86.0%) | 42/50 (84.0%) | 41/50 (82.0%) |
| object | 42/50 (84.0%) | 43/50 (86.0%) | 44/50 (88.0%) |
| goal | 43/50 (86.0%) | 40/50 (80.0%) | 39/50 (78.0%) |
| 10 | 27/50 (54.0%) | 23/50 (46.0%) | 25/50 (50.0%) |
| overall | 155/200 (77.5%) | 148/200 (74.0%) | 149/200 (74.5%) |

![Matched task success by suite](../v2_mem_02/figures/gen01_success_by_suite.png)

## Paired outcomes

| Treatment vs control | Matched cases | Mean paired success difference | Wins / losses | 95% task-cluster interval | Noninferiority (−5 pp) |
|---|---:|---:|---:|---:|---|
| V2-E3-Gripper vs F0-Original | 200 | -3.0% | 19 / 25 | [-10.0%, 4.0%] | False |
| V2-E3-Gripper vs V0-Cache | 200 | 0.5% | 23 / 22 | [-6.0%, 7.5%] | False |
| V0-Cache vs F0-Original | 200 | -3.5% | 20 / 27 | [-9.0%, 2.0%] | False |

Uncertainty resamples task clusters within suite (20,000 bootstrap draws); this avoids treating five initial states from one task as independent task identities. This is a regression/generalization-to-states campaign, not fully task-disjoint evaluation: the frozen E3 training/task audit found task-identity overlap, which is detailed in `data_overlap_audit.json`. Spatial tasks 4, 5, and 7 initial states 0–2 were excluded to prevent overlap with the earlier V2-MEM-01 regression set.

## Reproducibility and limits

Frozen scenario manifest: `experiments/kv_cache/outputs/trackb_vla_cache_semantic_fgbg_v2_gripper/v2_gen_01/scenario_manifest.json`. Official pinned suite checkpoint manifest and DINO tensor comparison are stored alongside this report. V2 preserves the parent E3-Gripper selector/cache policy. This report does not claim that projection-row omission implies latency improvement; policy success is compared on matched but independently executed trajectories. Control and treatment are not identical physical trajectories.


![40-task success heatmap](../v2_mem_02/figures/gen01_40_task_heatmap.png)

![Paired wins and losses](../v2_mem_02/figures/gen01_paired_wins_losses.png)


## Final interpretation

See the [evidence synthesis](DECISION_SYNTHESIS.md) for all eight decision questions, with the task-cluster noninferiority result and limits on the observational memory analyses.
