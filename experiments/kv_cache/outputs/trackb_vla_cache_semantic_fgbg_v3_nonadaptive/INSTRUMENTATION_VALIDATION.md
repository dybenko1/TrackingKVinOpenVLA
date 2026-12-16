# V3 timing and validation

The sequential supervisor gates primary episodes on a live preflight at task 4/state 0. The first decision compares instrumented V3 against restored V2 on the same observation without incoming state. Validation checks exact action, selector, outgoing K/V and attention tensor hashes, and zero omitted rows. The second decision receives the state from the first V3 action. It checks equal semantic and gripper outputs and eligible indices against V2 from a clone of the same incoming state. The validation compares instrumented and uninstrumented V3 from independent copies, including outgoing state, and asserts that V3 processes only the complement of eligible visual positions across all 32 layers while retaining full attention context. It checks exact absolute query positions, unchanged reused K/V on every layer, and updated active K/V. Finally a validation-only invalid gripper cutoff forces the existing fallback and compares the V2 and V3 masks, actions and outgoing state. The nine primary episodes start separately and use the original cutoff.

The primary timer reads the inherited CUDA event delta before the layer loop through the end of that loop. Layer-zero compaction is inside this interval. The auxiliary hook interval begins at layer zero entry after any layer-zero compaction, and includes the inherited post-event synchronization/logging before final norm. Report this boundary distinction when interpreting that auxiliary interval. The subsequent-decode, synchronized policy wall clock, observation-to-action frequency and simulator-loop frequency boundaries are inherited from V2-LATENCY-01. No per-layer synchronization or position copies are added during primary timing. Projection omissions use the first layer's actual full attention key context as the dense-width denominator because the V3 first layer's query input is already compacted. This gives the same full-token denominator the parent inferred from unpruned layer-zero query width. All other FLOP and row definitions are preserved.

Resume within the established Jetson container. The supervisor uses one lock and skips each already committed episode.

```bash
docker exec -d trackb-v1-coco-object-20261126 bash -c 'cd /opt/openvla/cache/datasets/v3_nonadaptive_01 && /opt/venv/bin/python -B -u run_latency_matrix.py >> supervisor.log 2>&1'
```

## Observed preflight

All checks passed on task 4/state 0. Decision 2 matched V2's 118 eligible positions, its exact semantic foreground and gripper-protection masks, and the detector confidence/location. V3 processed 174 of 292 query, hidden, K and V rows at every layer and retained 292 positions in the attention key context and outgoing prefill cache. This omitted 7,552 K/V projection rows across the 32 layers. Actual cache positions matched the absolute complement of the candidate set at every layer. Reused cache rows were bitwise identical to the saved incoming rows, and each layer updated at least one active row.

The inherited native prefill interval was 244.71 ms and the auxiliary hook interval was 182.29 ms for this preflight call. The native event starts before layer-zero compaction, whereas the auxiliary event starts inside the first layer hook. The difference between these intervals is meaningful in V3. The native timer is the primary metric. This preflight observation is excluded from all benchmark summaries.

The [checkpoint manifest](checkpoint_manifest.json) records the exact reused policy shard targets, runtime-verified E3 and detector digests and the equality of inherited source hashes to V2. Detailed validation arrays are in [the preflight artifact](validation/V3-E3-Gripper-NonAdaptive.json).
