# V2-MEM-03: offline characterization before KEEP

MEM-03 uses the existing V2-GEN-01 and V2-MEM-02 artifacts. It runs no new policy episodes, model inference, training, or KEEP runtime changes.

## Reports

- [Master decision report](MEM03_MASTER_REPORT.md)
- [MEM-03A: static and dynamic classification](STATIC_DYNAMIC_CLASSIFICATION.md)
- [MEM-03B: logical management granularity](MEMORY_GRANULARITY_REPORT.md)
- [MEM-03C: early-layer reuse opportunity](EARLY_LAYER_REUSE_OPPORTUNITY.md)
- [MEM-03D: relevance and schedule recycling](RELEVANCE_ENTROPY_RECYCLING.md)
- [KEEP architecture specification](KEEP_ARCHITECTURAL_SPECIFICATION.md)
- [Configuration lineage](CONFIGURATION_LINEAGE.md)
- [Data availability and limitations](DATA_AVAILABILITY_AND_LIMITATIONS.md)

## Reproducibility and validation

- [Run status](RUN_STATUS.json), [append-only run history](RUN_HISTORY.jsonl)
- [Shared 20-task calibration / 20-task assessment partition](partition_manifest.json)
- [Artifact provenance inventory](ARTIFACT_PROVENANCE_INVENTORY.json)
- [Final artifact checksum / retrieval manifest](ARTIFACT_MANIFEST.json)
- [Cross-workstream validation](ANALYSIS_VALIDATION.json)
- [Source-to-derived exact equality audit](derived_exact_parity.json)
- [CPU unit test results](unit_test_results.json)
- Reproduction commands and limits: [REPRODUCTION.md](REPRODUCTION.md)

## Figures

MEM-03 figures are linked in the master report. Historical V2-GEN/MEM-02 figures are linked there separately and are explicitly identified as inherited evidence rather than new MEM-03 results.

## Artifact handling

Compact tables, reports, validation JSON, and figures are suitable for Git. Large per-decision CSVs and per-episode NPZs remain in local persistent experiment storage; their locations and hashes are recorded in `ARTIFACT_MANIFEST.json`. Do not interpret frozen-input row counts or feature drift as measured latency, actual counterfactual K/V error, or task success.
