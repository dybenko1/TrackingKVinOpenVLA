# Matched benchmark reproduction

Container: `trackb-v1-coco-object-20261126`, image `openvla-talk2dino-siglip:20261116`; Torch 2.6.0, Transformers 4.49.0, BF16. Source is in `experiments/kv_cache/experiments/level1_level2_execution_optimization/`.

The benchmark used 36 saved policy RGB/mask observations (4 per task/state scenario), a rebuilt full-refresh anchor per image, and independent cache restoration for every call. It did not replay aged rolling caches. The measured 324-row CSV is published at `shared_benchmarks/matched_prefill_c2_calls.csv`; the container output directory copy remains local because it was created by the container user.

```bash
# Fresh/B2/B3 manager comparison, randomized 5 repeats
B2B3_MATCHED_OUT=/opt/openvla/cache/diagnostics/runtime_latency_audit/matched_b2_b3 \
python -u experiments/kv_cache/experiments/level1_level2_execution_optimization/matched_b2_b3_benchmark.py \
  --per-scenario 4 --repeats 5

# B2 prefill event follow-up (same manifest, 3 repeats)
B2B3_MATCHED_OUT=/opt/openvla/cache/diagnostics/runtime_latency_audit/matched_b2_b3 \
python -u experiments/kv_cache/experiments/level1_level2_execution_optimization/matched_b2_b3_benchmark.py \
  --per-scenario 4 --repeats 3 --arms B2

# Fresh/B3/C2 matched prefill and wall timings (3 repeats, one warmup)
python -u experiments/kv_cache/experiments/level1_level2_execution_optimization/matched_prefill_profile.py \
  --manifest /opt/openvla/cache/diagnostics/runtime_latency_audit/matched_b2_b3/sample_manifest.json \
  --output experiments/kv_cache/outputs/runtime_latency_audit/shared_benchmarks/matched_prefill_c2 \
  --repeats 3 --warmups 1 --execute
```

Use `PYTHONPATH=$PWD` from the worktree root. Run only one of these GPU commands at a time. These commands reproduce the controlled execution microbenchmark, not the original nine-episode trajectories or aged-cache state.
