# Semantic-temporal KV reuse study

This work is being completed phase-by-phase. Numerical parity and temporal classification are complete; P2–P4 remain in progress.

- [Master status](RUN_STATUS.json)
- [P0 numerical report](P0_numerical_parity/NUMERICAL_PARITY_REPORT.md)
- [P1 temporal report](P1_temporal_model_comparison/TEMPORAL_COMPARISON_REPORT.md)
- [P1 sequence gallery](P1_temporal_model_comparison/TEMPORAL_GALLERY.md)
- [Phase completion summary](phase_completion_summary.json)

P0 found exact D-vs-Fresh prefill logits on 108/108 and exact reused K/V rows, but selective-vs-dense action sequences matched on 100/108. P1 compared 2,717 saved frames and 2,699 consecutive pairs. It does not claim reuse coverage because selector replay parity was not established. Oracle-role metrics are excluded pending spatial validation.

Large model and feature caches remain local and are not included.
