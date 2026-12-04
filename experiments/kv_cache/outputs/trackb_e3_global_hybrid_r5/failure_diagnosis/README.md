# Mechanistic KV-reuse failure diagnosis — completed bounded study

**Status: COMPLETE WITH DOCUMENTED LIMITATIONS.** Read [the full diagnostic report](DIAGNOSTIC_REPORT.md) for the findings and research decision.

## Main findings

- **A — Semantic queries:** cabinet/drawer and ramekin are omitted from the frozen task-query map. Added queries improve recall only at the permissive 0.409 operating point and substantially expand protected foreground; causal task benefit is not established.
- **B — K/V context:** recomputed-token divergence grows with LLM depth. For reused tokens at later layers, temporal drift exceeds source-context error in the measured sample; historical-source cleaning did not change decoded errors in the six-cell B1 comparison.
- **C — Attention feedback:** Fresh and assembled attention rankings are close but can change the protected set. Previous-step Fresh-attention substitution has no consistent action-error benefit in the fixed-observation study.

These were offline fixed-observation analyses. No training, new policy-controlled actions, or permanent cache-policy changes were performed.

## Reports and reproducibility

- [Full report](DIAGNOSTIC_REPORT.md)
- [Run status and limitations](RUN_STATUS.json)
- [Hypothesis evidence summary](hypothesis_evidence_summary.json)
- [Configuration and fingerprints](diagnostic_configuration.json), [source/data fingerprints](run_fingerprints.json)
- [Per-query role metrics](role_grounding_metrics.csv), [summary](role_grounding_summary.csv)
- [Same-observation threshold replay](cross_threshold_common_observation_replay.csv)
- [Teacher-forced logits](teacher_forced_action_logits.csv)
- [Rolling source history and drift](rolling_source_history_metrics.csv), [source error summary](rolling_source_error_summary.csv)
- [Historical K/V interventions](historical_source_interventions.csv)
- [Attention feedback replay](sequential_attention_feedback_metrics.csv)
- [Diagnostic gallery](visual_gallery/README.md)
- [Figures](figures/)
- [Data availability and scope](diagnostic_data_gaps.csv)

The role-query maps were recomputed using frozen models on saved RGB observations. Distinct oracle masks for cabinet, drawer, ramekin, and stove are unavailable. The experiment has no validated per-frame grasp/contact labels and does not infer closed-loop task success from action agreement.
