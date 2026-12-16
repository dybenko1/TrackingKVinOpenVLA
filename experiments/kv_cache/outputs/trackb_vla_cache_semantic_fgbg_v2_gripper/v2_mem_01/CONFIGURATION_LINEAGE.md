# Configuration lineage — V2-MEM-01

- Frozen parent V2-E3-Gripper source: `0889080716028aa808af65c3321018e8d4939c57`; E3 epoch-26 SHA-256 `7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4`; gripper checkpoint SHA-256 `89c1cda35d59f4bed720c63b76100c969df3650fee22c630a384c0cf07fb255f`.
- Published branch base for this work: `154cb2cc2b14c53f752e9fdba3e64f8eb204efa7` (V3 report).
- Runtime container: `trackb-v1-coco-object-20261126`. Runtime versions, actual loaded source paths, and hashes are in [RUNTIME_MANIFEST.json](RUNTIME_MANIFEST.json).
- Experimental delta: passive observation hooks and durable NPZ recording only. The parent selector, refresh policy, model checkpoint, cache semantics, and policy architecture remain unchanged.
- Dataset: same nine LIBERO Spatial regression scenarios (tasks 4/5/7 × initial states 0/1/2), seed 7, 10 settling steps, horizon 220.
- Analysis calibration: state 0; states 1 and 2 reported as the held-out portion of this small matrix, not a blind generalization holdout.
- Original runner source revision: `9c4742931c65b8dff8b36e6872745b59d62a757e`; V2 runner source revision: `0889080716028aa808af65c3321018e8d4939c57`.
- All 9 episodes completed and generated 1,186 per-decision arrays. Raw arrays remain local under `cache/datasets/v2_mem_01/closed_loop`. The per-file SHA-256 list and aggregate manifest checksum are in [LOCAL_ARTIFACT_MANIFEST.json](LOCAL_ARTIFACT_MANIFEST.json).
