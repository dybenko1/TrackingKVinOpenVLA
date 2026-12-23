# Data availability and limitations

This inventory records the artifacts available locally for MEM-03. Its reproducible source is `audit_artifacts.py`; the machine-readable output is `ARTIFACT_PROVENANCE_INVENTORY.json`. The scientific parent is the published V2-GEN-01 / V2-MEM-02 campaign at commit `ca137163972a2f09eaf6bd36233c6df89b2fd494`.

| Suite | V2 episode ledgers | Decision records | Decision NPZ files | Fresh-reference NPZ files |
|---|---:|---:|---:|---:|
| LIBERO Spatial | 50 | 6,476 | 6,476 | 148 |
| LIBERO Object | 50 | 7,867 | 7,867 | 151 |
| LIBERO Goal | 50 | 7,806 | 7,806 | 150 |
| LIBERO-10 | 50 | 20,227 | 20,227 | 154 |
| **Total** | **200** | **42,376** | **42,376** | **603** |

The parent GEN-01 published ledger reports 600 complete episodes across the three configurations. The count above independently inventories the 200 V2 ledgers and their associated files; it is not an independent re-execution of the benchmark.

Of the 42,376 recorded V2 decisions, 41,864 have a 32-entry schedule, 200 initial decisions have no schedule, and 312 subsequent decisions have no schedule. Every one of the 312 is recorded as both a full-refresh decision and a fallback. Schedule length and fallback flags alone do not prove exact reconstruction of candidate membership, ordering or pruning. The MEM-03D validation artifacts provide that separate check.

The partition manifest lists 40 distinct suite/task identities and 200 unique V2 episode identifiers, with five calibration and five assessment tasks per suite. Its stored SHA-256 values match the actual `scenario_results.csv` and `data_overlap_audit.json` source files. The field `source_scenario_sha256` refers to the results CSV, rather than `scenario_manifest.json`. The inventory also records hashes of the scenario manifest, configuration, checkpoint manifest and partition manifest.

A representative decision NPZ contains FP16 DINO features of shape `[256, 1024]`, semantic and gripper masks, a global relevance mask, per-layer processed masks and source steps of shape `[32, 256]`, source-relative distances, and action-token IDs. The initial inventory was a sampled schema inspection only. It is superseded for the 17 retained derived fields by `derived_exact_parity.json`: all 42,376 source decisions across all 200 episodes were compared field by field for exact value, dtype and shape parity, totaling 12,932,561,936 elements with zero mismatches. It records SHA-256 for each derived episode archive and verifies the corresponding source/derived relation. This audit does not SHA-256 every original per-decision NPZ individually; the raw source NPZ files remain local under `v2_gen_01/closed_loop/`.

Fresh-reference K/V and action comparisons are sampled; they do not cover every decision. Raw attention tensors and action-logit score margins are not established as available. The exact audit is limited to the retained fields represented in the derived schema and is not a claim that omitted raw fields were preserved.

All counterfactuals use previously recorded trajectories. Their processed-row accounting and reconstructed source metadata do not directly measure counterfactual K/V tensors, action success, GPU latency or safe reuse. Assessment uses a task partition of previously studied data and is not an independent final deployment validation.
