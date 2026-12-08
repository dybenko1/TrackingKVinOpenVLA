# CEO-V2 F1 Independent Validation Report

**Result:** PASS for publication of this compact F1 CPU-tested candidate/status snapshot.
**Validator:** `/root/ceo_v2_validator` (independent, read-only review).
**Scope:** CPU implementation, F0 workload arithmetic/T3-S contract, source/output provenance gate and saved-artifact pairing.
**Limit:** This does not validate CUDA/model-level parity or authorize a GPU run.

## Evidence checked

- Final bounded CPU test suite: **32 passed, 0 failed in 8.39 s**, `CUDA_VISIBLE_DEVICES=''`.
- `py_compile`, `git diff --check`, and JSON parsing passed.
- Independent validator re-hashed every file in `SOURCE_FILE_MANIFEST.json`; file sizes and hashes match. Manifest SHA-256: `a1ac57592d45fc1182a2f55b489a2ed2287f2258e17f5e64e643b550e5ede6eb`.
- CEO runtime hook requires a full host Git SHA, branch, explicit dirty flag/diff hash and immutable container name/image identity before model loading. It records loaded source modules, OpenVLA snapshot/index/four weight shards, processor/tokenizer identity and auxiliary E3/CLIP/detector checkpoint hashes. The actual K/V cache class and layout are captured after an untimed fresh anchor and before timed calls. Run paths refuse reuse/overwrite.
- CPU preflight paired 36 saved RGB/mask observations; all paired arrays match. Source-step maps agree for 35/36. The sole diagnostic difference is task 7/state 2/step 48, visual token 98 (B2 source 47, B3 source 46). The benchmark rebuilds common full-Fresh anchors and does not present this as aged-cache parity.
- Corrected F0 workload arithmetic, T3-S fixed-state parity plus separately evolving replay design, and exclusive GPU gate were reviewed.

## GPU gate

The latest host snapshot showed no user CUDA process (`probe_aj2.py` was absent), the validated container was running, and three `tegrastats` samples showed `GR3D_FREQ 0%`. That is an idle snapshot, not a lab-reserved exclusive GPU window. No model was loaded and no GPU benchmark was run. Keep F2/model work blocked until an explicit exclusive lease/window is confirmed.
