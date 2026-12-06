# E3-RP + Gripper Protection — Closed-Loop Task-Relevance Ablation

## Result summary

| Configuration | Success | Mean steps | Semantic FG | Actual visual K/V reuse | Mean latency |
|---|---:|---:|---:|---:|---:|
| Historical original E3 + gripper + TR20% | 9/9 | 115.7 | 22.3% | 49.4% | 1544.0 ms |
| A_original_e3_gripper_tr0 | 7/9 | 149.1 | 23.8% | 60.4% | 1553.6 ms |
| B_robotics_prompts_gripper_tr0 | 7/9 | 152.8 | 23.0% | 61.2% | 1553.4 ms |
| C_robotics_prompts_gripper_tr20 | 6/9 | 150.9 | 25.2% | 47.7% | 1556.9 ms |

The historical configuration is a prior run and not a contemporaneous control. The nine cells are a regression benchmark, not independent generalization evidence. Reuse includes full-refresh decisions in the denominator.

## Per-scenario outcomes

| Configuration | Scenario | Success | Decisions | Actual reuse | Mean latency |
|---|---|---:|---:|---:|---:|
| A_original_e3_gripper_tr0 | task4/state0 | yes | 132 | 62.3% | 1546.3 ms |
| A_original_e3_gripper_tr0 | task4/state1 | no | 220 | 61.8% | 1564.8 ms |
| A_original_e3_gripper_tr0 | task4/state2 | yes | 130 | 63.1% | 1548.4 ms |
| A_original_e3_gripper_tr0 | task5/state0 | yes | 113 | 64.5% | 1545.5 ms |
| A_original_e3_gripper_tr0 | task5/state1 | yes | 103 | 64.8% | 1542.7 ms |
| A_original_e3_gripper_tr0 | task5/state2 | yes | 97 | 63.9% | 1539.1 ms |
| A_original_e3_gripper_tr0 | task7/state0 | yes | 199 | 59.2% | 1561.5 ms |
| A_original_e3_gripper_tr0 | task7/state1 | yes | 128 | 57.5% | 1543.6 ms |
| A_original_e3_gripper_tr0 | task7/state2 | no | 220 | 53.4% | 1564.5 ms |
| B_robotics_prompts_gripper_tr0 | task4/state0 | yes | 143 | 63.2% | 1553.2 ms |
| B_robotics_prompts_gripper_tr0 | task4/state1 | no | 220 | 60.7% | 1568.4 ms |
| B_robotics_prompts_gripper_tr0 | task4/state2 | yes | 140 | 62.8% | 1550.5 ms |
| B_robotics_prompts_gripper_tr0 | task5/state0 | yes | 101 | 64.2% | 1541.5 ms |
| B_robotics_prompts_gripper_tr0 | task5/state1 | no | 220 | 63.9% | 1566.7 ms |
| B_robotics_prompts_gripper_tr0 | task5/state2 | yes | 96 | 63.5% | 1537.8 ms |
| B_robotics_prompts_gripper_tr0 | task7/state0 | yes | 182 | 58.6% | 1554.7 ms |
| B_robotics_prompts_gripper_tr0 | task7/state1 | yes | 127 | 57.7% | 1537.7 ms |
| B_robotics_prompts_gripper_tr0 | task7/state2 | yes | 146 | 57.0% | 1544.5 ms |
| C_robotics_prompts_gripper_tr20 | task4/state0 | yes | 136 | 50.1% | 1631.9 ms |
| C_robotics_prompts_gripper_tr20 | task4/state1 | yes | 144 | 50.6% | 1568.5 ms |
| C_robotics_prompts_gripper_tr20 | task4/state2 | yes | 132 | 50.6% | 1539.2 ms |
| C_robotics_prompts_gripper_tr20 | task5/state0 | yes | 103 | 52.1% | 1528.0 ms |
| C_robotics_prompts_gripper_tr20 | task5/state1 | yes | 89 | 52.2% | 1526.8 ms |
| C_robotics_prompts_gripper_tr20 | task5/state2 | yes | 94 | 51.1% | 1529.5 ms |
| C_robotics_prompts_gripper_tr20 | task7/state0 | no | 220 | 45.6% | 1554.4 ms |
| C_robotics_prompts_gripper_tr20 | task7/state1 | no | 220 | 42.6% | 1556.9 ms |
| C_robotics_prompts_gripper_tr20 | task7/state2 | no | 220 | 44.3% | 1553.5 ms |

## Fixed experiment and provenance

- OpenVLA revision: `962318cec55ac10993ff0f5f43eda9a270b4c873`; original policy weights and action decoding retained. Fresh action tokens, logits and decoded actions were bitwise equal across native OpenVLA, original E3 and E3-RP block-24 variants on the preflight observation.
- Original E3 epoch 26 SHA-256: `7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4`; seven original Talk2DINO templates.
- E3-RP epoch 26 SHA-256: `631836a645eccc5a6c7bb3b1913f0ba24384f87a83458871ee2cec06ca6b664a`; role-routed three-template bank fingerprint `06027f51a7d44a7b2d1893c4d60344c569ea109a40e0b03fc59649980361c865`.
- CLIP ViT-B/16 SHA-256: `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`. Threshold remained 0.475, scoring remained RAW sigmoid cosine; no CLEAN/PAMR, threshold calibration or training was performed.
- Gripper detector SHA-256: `89c1cda35d59f4bed720c63b76100c969df3650fee22c630a384c0cf07fb255f`; frozen threshold `0.101086`. Its training feature source was original E3 block-24 output. For all three arms, detector features were recreated from the actual captured 261-token sequence by one frozen original E3 block-24 operation. This adds one block operation but no second full DINO forward. Detector outputs were bitwise identical across semantic arms on the paired observation.
- Policy settings: tasks 4, 5, 7; states 0, 1, 2; seed 7; 10 settling decisions; horizon 220; BG-streak limit 5; rolling per-token K/V.

## Configurations

- A: original E3, gripper 3×3, task relevance disabled.
- B: E3-RP, gripper 3×3, task relevance disabled.
- C: E3-RP, gripper 3×3, 20% of eligible background ranked by previous-decision layer-15 assembled attention.
- For A/B, no auxiliary attention capture or ranking ran; the attention mask was all false. For C, the existing attention algorithm and ranking/rounding were reused.

## Validation

The frozen selector matched the inherited 10% selection reference on deterministic masks; 0% attention produced no protected patches; C matched the existing 20% ranker; no reused token fell inside the mandatory gripper region. The shared input sequence was `[1,261,1024]`, and captured semantic features were `[1,256,1024]`; full DINO executed once per observation. The detector’s 3×3 mask mapped to native row-major visual positions, with edge clipping (9 interior tokens, 4 at a corner).

The dense-project-then-substitute validation passed for all arms across 32 decoder layers. Reused K/V entries matched the independently substituted source values bitwise. Selective K/V projection rows were reduced according to the selected mask, while Q remained full. Fresh K/V rows showed BF16 row-shape rounding differences (maximum reported K/V element difference is in `dense_substitution_validation.json`); selective-vs-dense action tokens matched for C but not A/B on this bounded reference. This action difference is reported as a numerical/reference diagnostic, not silently classified as parity. Full-refresh action parity passed separately.

## Cache use and latency

See `configuration_summary.json`, `projection_skip_metrics.csv`, `per_decision_metrics.csv` and `latency_metrics.json`. Reported reuse is actual token reuse, not semantic background coverage. Actual omitted K and V projection rows count projection work skipped across all 32 layers. End-to-end latency includes policy inference and the frozen detector feature-space recreation/head. A skipped-row count is not a latency improvement claim. A/B attention-capture cost is zero by design; C captures previous-step attention on refresh/reuse calls as implemented in the validated rolling runner.

## Historical comparison

Historical reference: original E3 + detector + TR20%, `9/9`, `115.7` mean steps, `49.4%` actual reuse, `1544.0 ms` mean latency. Values were re-read from `experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation/configuration_summary.json` (SHA-256 `fee9b4c49f4a60ae74e3e2ee2c4720b438440ebf4368cbbf706f99602ac536c5`) and were not rerun. See `paired_scenario_outcomes.csv` for recovered/regressed cells and differences; different policy trajectories make causal attribution to one mask component invalid.

## Runtime and limitations

- Runtime container: `trackb-v1-coco-object-20261126`; software: Python `3.12.3`, PyTorch `2.6.0`, CUDA `12.8`, device `Orin`. Existing container reports Transformers 4.49 / tokenizers 0.21 despite OpenVLA's expected 4.40.1 / 0.19.1; dependencies were not changed.
- The simulator emitted missing default LIBERO dataset-path and optional `cv2` warnings, but the smoke and policy episodes executed.
- One initial smoke attempt surfaced a stale no-attention assertion that omitted the new mandatory gripper mask. The assertion was fixed to include semantic OR gripper OR streak while preserving the no-gripper behavior; the corrected three-arm smoke and dense reference passed.
- Results reflect nine fixed task/state seeds and are not a blind test. Historical runs are not contemporaneous. The detector block recreation is additional compute and is included in latency. No KV-cache safety or speedup conclusion follows from projection skipping alone.

## Files

- [Run status](RUN_STATUS.json)
- [Configuration](experiment_configuration.json)
- [Checkpoint identity](checkpoint_identity_validation.json)
- [Preflight](preflight_validation.json)
- [Common-observation comparison](common_observation_comparison.csv)
- [Per-scenario results](per_scenario_metrics.csv)
- [Paired historical outcomes](paired_scenario_outcomes.csv)
- [Per-decision masks and overlaps](mask_overlap_metrics.csv)
- [Actual K/V projection skips](projection_skip_metrics.csv)
- [Latency](latency_metrics.json)
- [Visual gallery](visual_gallery/README.md)

## Reproduction

Inside the validated container, from the worktree, run `python experiments/kv_cache/experiments/e3_global_hybrid_r5/run_e3rp_gripper_ablation.py --resume`. This resumes only complete episodes matching the immutable configuration and source fingerprint. Report generation: `python experiments/kv_cache/experiments/e3_global_hybrid_r5/finalize_e3rp_gripper_ablation.py`.
