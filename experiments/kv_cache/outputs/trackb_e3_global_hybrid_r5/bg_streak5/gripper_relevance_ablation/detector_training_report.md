# Lightweight gripper keypoint detector

This separately trained head consumes the native frozen E3/OpenVLA DINO patch features already produced from the policy RGB. It does not execute a second visual backbone and does not modify E3, DINOv2, SigLIP, or OpenVLA. Training labels are simulator-projected `gripper0_grip_site` points from complete demonstrations disjoint from the detector development and held-out demonstrations.

The head is `LayerNorm(1024) → Linear(1024,256) → GELU → Linear(256,1)`, followed by a 256-way spatial softmax and soft-argmax coordinate. Development-only confidence calibration maximizes accepted coverage subject to at least 95% within-one-patch accuracy when attainable; otherwise the fallback selection rule in `detector_validation.json` is used. Below-threshold detections force a full visual refresh.

- Parameters: 264,705
- Checkpoint: `/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_e3_global_hybrid_r5/bg_streak5/gripper_relevance_ablation/detector_checkpoints/best_dev.pt`
- SHA-256: `89c1cda35d59f4bed720c63b76100c969df3650fee22c630a384c0cf07fb255f`
- Epoch selected by development mean keypoint error: 30
- Train/development/held-out valid keypoints: 4891/1126/752; off-screen/invalid rows excluded: 109/26/16
- Held-out center error: mean 2.09px, median 1.49px, P95 6.10px
- Held-out exact patch accuracy: 0.822; within-one-patch accuracy: 1.000
- Held-out detector acceptance/detection rate at frozen threshold: 1.000; fallbacks: 0.000
- Head-only CUDA latency: 0.065 ms/image; live end-to-end overhead is separately measured during policy evaluation.

See `detector_validation_overlays/` for RGB-space predicted (red) and simulator-projected (green) center comparisons. The live rollout role-mask diagnostics quantify how much rendered gripper occupancy lies inside the predicted 3×3 patch neighborhood.
