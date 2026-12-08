# CEO-V2 F1 Implementation Report

**Status:** CPU implementation and bounded integrity tests complete; GPU-dependent F2 is waiting for an exclusive Jetson window.
**Branch/base:** `thesis/trackb-dense-grounding-v2` / `c27ebcbcce5f0e03dc178ea364519b723391308b`
**F0 amendment:** `CEO_V2_F0/F0_AMENDMENT_1.md`

## Implemented in this package

- Level 1 in-place rolling-cache updates retain validated cache-owned layer references and fail closed on active transaction validation or row-write errors.
- Level 2 memoizes rectangular causal masks for an unchanged prefill mask/active-position set, with identity/version-based invalidation and safe bypass when version tracking is unavailable.
- CEO-V2 opt-in in-process provenance capture records loaded module paths and SHA-256 values, host-injected commit/branch/dirty-diff identity, package/runtime details and checkpoint hashes, completed after an untimed full-prefill anchor and before any timed call. The normal non-CEO benchmark path remains opt-in and unchanged.

### Management classification

- Level 1 write-path changes are **Class A**, intended execution/storage-equivalent fail-closed behavior; CPU tensor ownership and failure-injection checks pass, but actual-model cache/action parity remains unverified pending the GPU gate.
- Level 2 rectangular-mask memoization is **Class A**, intended to return the exact existing mask for unchanged prefill tensors; CPU mask equality/invalidation checks pass, but SDPA/model-level parity remains unverified pending the GPU gate.
- Provenance instrumentation is diagnostic-only and opt-in. It is intended to leave outputs unchanged; since no model was loaded, runtime output parity has not been measured.

### Actual work ownership

- Lead `/root`: integration, provenance, F0 amendments, GPU lease/scheduling ownership.
- Agent 1 `/root/targeted_level1`: `inplace_kv_cache.py` and its focused tests.
- Agent 2 `/root/targeted_level2`: `hidden_state_skip.py` and its focused tests.
- Agent 4 `/root/ceo_v2_validator`: independent F0/F1 review, read-only.
- Agent 3: queued for the serialized measurement stage; no GPU execution agent has been assigned because the exclusive window is unavailable.

Implementation used the shared target worktree with disjoint file ownership and no agent commits. Four live slots were used during implementation (Lead + Agents 1, 2 and 4); they did not run concurrently on the GPU.

## Validation performed

Command (inside `trackb-v1-coco-object-20261126`, with CUDA disabled):

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD" python -m pytest -q \
  experiments/kv_cache/experiments/level1_level2_execution_optimization/test_inplace_kv_cache.py \
  experiments/kv_cache/experiments/level1_level2_execution_optimization/test_hidden_state_skip.py \
  experiments/kv_cache/experiments/level1_level2_execution_optimization/test_runtime_provenance.py
```

**Final result after provenance hardening: 32 passed in 8.39 seconds.** Two environment warnings remain: deprecated `TRANSFORMERS_CACHE`, and installed NumPy 2.5.2 is newer than SciPy's declared `<2.5` range. These tests are CPU-only; no checkpoint/model was loaded, no GPU was used, and no policy benchmark was run. Python compilation, JSON parsing for agent assignments and `git diff --check` all pass. Code review corrections included importing the pinned E3 SHA, requiring the actual loaded `run` module, making optional provenance modules conditional on actual imports, hashing all four OpenVLA weight shards plus index/config and processor/tokenizer identity, recording actual cache class/layout after the first untimed full-prefill anchor, enforcing immutable CEO output paths, and requiring host commit/branch/dirty/diff/container identity before model loading. The suite was rerun after these changes.

The CPU saved-pair preflight command used was:

```sh
docker exec -e CUDA_VISIBLE_DEVICES='' -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONPATH=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2 -e B2B3_MATCHED_OUT=/opt/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/level1_level2_execution_optimization/CEO_V2/F2/cpu_preflight trackb-v1-coco-object-20261126 sh -lc 'cd /opt/openvla/cache/worktrees/trackb-dense-grounding-v2 && python experiments/kv_cache/experiments/level1_level2_execution_optimization/matched_b2_b3_benchmark.py --preflight-only --per-scenario 4 --arms Fresh,B2,B3'
```

## Provenance and scheduling gates

A CPU-only in-container import probe previously confirmed the current mounted source resolution, but the actual model-loaded in-process manifest has not yet been produced. The container's `.git` pointer references host-only worktree metadata, so the host must inject branch, commit and dirty-diff hash into each worker. The CEO path also requires the host-injected container name and immutable image ID before model loading. The same process hashes the modules it actually imported after loading the model, records the OpenVLA revision/shards, CLIP/E3/detector checkpoints, tokenizer/processor, host branch/commit/dirty-diff and container identity, then records the actual K/V cache class and layout after its first untimed fresh anchor and before any timed call.

The latest read-only check did not find `probe_aj2.py` or another user CUDA workload; only NVIDIA system daemons were present. The validated container is running with immutable image ID `sha256:c86805fdb29ae95aa84f146246bc0b4351230ae9524cb77084866fb497e29db7`. Three `tegrastats` samples showed `GR3D_FREQ 0%`. This establishes a momentarily idle snapshot, not a lab-reserved exclusive GPU window or lease. No model was loaded and no GPU benchmark started. **Wait for the explicit exclusive window before model load.**

## Saved-artifact CPU preflight

`matched_b2_b3_benchmark.py --preflight-only --per-scenario 4 --arms Fresh,B2,B3` selected 36 exact paired RGB/mask observations (four per each of nine scenarios); the arrays were byte-equal across B2/B3. Source-step maps agreed for 35/36 pairs. The one mismatch is task 7/state 2/step 48, patch index 98 (B2 source step 47, B3 source step 46). This was preserved as diagnostic evidence; the matched benchmark builds a new common full-Fresh anchor per RGB and therefore does not use these historical source maps for its timed cache state. Do not treat this preflight as aged-cache parity. The compact manifest is `CEO_V2/F2/cpu_preflight/sample_manifest.json`.

## Next gate

The independent validator has signed off the compact F1 CPU snapshot. F2 remains blocked until the Lead owns/confirms an explicit exclusive GPU lease. It must first capture actual in-process provenance and run structural/fresh-parity checks; only passing arms can enter timed packages.

## Source snapshot

Implementation base commit: `c27ebcbcce5f0e03dc178ea364519b723391308b`; exact package and loaded-dependency file hashes are listed in `SOURCE_FILE_MANIFEST.json`. The commit containing the published CPU snapshot will be verified separately. Exact changed and runtime-dependent file set and per-file SHA-256 values are recorded in `SOURCE_FILE_MANIFEST.json` (manifest SHA-256: `a1ac57592d45fc1182a2f55b489a2ed2287f2258e17f5e64e643b550e5ede6eb`). The preexisting modified adaptive runner is listed separately and is not owned or staged by this implementation..
