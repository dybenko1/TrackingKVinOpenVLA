# Configuration lineage

- Scientific parent: V2 E3-Gripper, exact KEEP-B-01 V2 control implementation at commit `e0e5a6bb608db14e7a028774563d2c8c33bf61c5`.
- Scenario parent: exact 36-scenario manifest used by KEEP-B-01 and HTA-01. The local source path and SHA-256 are recorded in `campaign_plan.json`.
- Model: existing OpenVLA LIBERO suite checkpoint snapshots, E3 Expanded epoch-26 projection, and frozen validated gripper detector. Paths and hashes are recorded in runtime manifests after load.
- Text cache: new episode-local cache only. It is not checkpointed or persisted between episodes.
- Runtime: existing `trackb-v1-coco-object-20261126` container, its installed OpenVLA dependencies, pinned VLA-Cache implementation methods, and Transformers source loaded by the container. The experiment runner explicitly loads eager/manual attention because the shared OpenVLA utility hard-codes FlashAttention 2.
- Experimental delta: exactly zero, five, ten, or twenty early layers reuse both text-token K/V projections for four decisions after each refresh. All four arms run the same V2 selector, cache code, attention backend, precision and simulator settings.

No E3, detector, OpenVLA or other model weights are modified. Runtime loading updates the local overlay's Hugging Face `auto_map`/modeling source as part of the established checkpoint loader. Those metadata-file side effects are not weight updates and are recorded in execution provenance.
