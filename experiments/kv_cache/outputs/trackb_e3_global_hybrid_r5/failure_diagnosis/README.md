# Mechanistic KV-reuse failure diagnosis — bounded evidence

**Status: partial diagnostic, not a completed causal investigation.**

Start with [DIAGNOSTIC_REPORT.md](DIAGNOSTIC_REPORT.md). The report separates verified implementation facts, measured associations, controlled fixed-observation interventions, and unresolved causal tests.

## Main artifacts

- [Machine-readable status](RUN_STATUS.json)
- [Hypothesis evidence summary](hypothesis_evidence_summary.json)
- [Configuration and thresholds](diagnostic_configuration.json)
- [Artifact inventory](artifact_inventory.json)
- [SHA-256 artifact index](artifact_checksums.json)
- [Sequential attention paired metrics](sequential_attention_feedback_metrics.csv)
- [Sequential attention aggregate and scenario bootstrap](sequential_attention_feedback_summary.json)
- [Exact attention protection-set overlap](attention_protection_overlap.csv)
- [B2/B4 layer-group counterfactuals](source_and_layer_intervention_metrics.csv)
- [Query and role action interventions](oracle_role_refresh_interventions.csv)
- [Six representative observation panels](visual_gallery/README.md)
- [Figures](figures/)

The sequential replay used saved observations only; no actions were applied to the simulator. No training, new policy rollouts, threshold changes, or permanent cache modifications were made.
