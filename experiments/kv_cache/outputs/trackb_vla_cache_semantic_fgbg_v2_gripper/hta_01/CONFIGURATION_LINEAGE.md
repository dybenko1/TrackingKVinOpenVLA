# HTA-01 Configuration Lineage

- HTA branch base: KEEP-B-01 publication commit `e0e5a6bb608db14e7a028774563d2c8c33bf61c5`.
- V2 scientific parent: V2 E3-Gripper and the source-referenced KEEP-B-01 implementation. HTA does not incorporate KEEP-A/B as a treatment or modify the parent policy.
- Frozen scenario source: sibling KEEP-B-01 `scenario_manifest.json` (file SHA-256 `74298f30bff84e5c38cbfbb095675f65eda7b548828802ef7f2f5fa9894f5998`). HTA's `scenario_manifest.json` is a JSON reserialization of the same parsed manifest object, so its file SHA-256 is `bb48500be7fd38fca75f42010ad981d26cee6253f7438521fdf4083019950b9d`; all 36 scenario records and frozen seed, settling steps, and horizons compare equal. The manifest's own `source_manifest_sha256` (`07b1b0298840e5da37b2ffca59ed7dff48c1026cd8ec1287ab06cb612b64824b`) identifies the upstream V2 scenario manifest used to construct KEEP-B. The earlier wording that the KEEP-B file itself had this SHA and was copied byte-for-byte was inaccurate.
- Manifest: 36 scenarios, 12 suite/task identities, four suites, three states per task, seed 7, ten settling steps. Official horizons are stored per entry.
- Runtime checked inside container: `trackb-v1-coco-object-20261126`; `/opt/venv` PyTorch 2.6.0, Transformers 4.49.0 by default, with execution PYTHONPATH resolving pinned VLA-Cache Transformers 4.47.0, CUDA 12.8, FlashAttention 2.7.4.post1, Orin.
- Frozen model/weights and selector are inherited from V2 E3-Gripper. Exact resolved hashes and import paths will be recorded in `RUNTIME_MANIFEST.json` during F2 before any episode run.
