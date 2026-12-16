# V3 uniform reuse implementation

V3 is an independent runner configuration derived from the V2-LATENCY-01 parent commit `9c4742931c65b8dff8b36e6872745b59d62a757e`. The runner installs `uniform_reuse.py` on its own model instance before the first episode. The V2 source, inherited VLA-Cache checkout and mounted Transformers fork are untouched.

| Control point | V2 | V3 |
|---|---|---|
| Eligibility | E3 background minus the gripper mask and inherited task relevance exclusions | Identical selector and previous-decision layer-15 attention |
| Reuse fraction | Entropy-derived schedule | Fixed 1.0 vector |
| Pruning points (zero-based) | 2, 6, 9, 11 | 0 |
| Selective prefill query and hidden rows | Shrink progressively | One compaction before layer 0, propagated through all layers |
| Attention key/value context | Full context with cached positions retained | Same inherited full context and absolute positions |

The scoped callback replaces only `openvla_utils.get_layer_mask_schedule`, which the E3 hook calls after finding nonempty eligible positions. No attention entropy or growth scheduling is computed in V3. The fixed schedule keeps the fork's existing active-reuse contract: a non-null schedule, eligible positions, and a multi-token prefill. It is allocated once on the decoder device. The process-local replacement is confined to the dedicated V3 worker and reversible for parity validation.

The fork's `LlamaModel.forward` builds the full absolute position sequence and causal mask before entering its timed layer loop. At layer 0, the existing compaction removes the eligible hidden rows, cache-write positions and causal mask query rows. No new positions are generated and the key axis is retained. Later layers receive the same compacted query and hidden positions. Their K/V projections run on the remaining rows and `DynamicCache.update` writes those K/V entries at their absolute positions using `index_copy_`; entries for eligible positions come from the previous decision. A full initial prefill establishes all cache rows and layer-zero length and position bookkeeping before any selective reuse. Subsequent one-token action forwards still use the inherited append path.

The inherited E3 fallback clears the reuse controls and incoming cache when the eligible set is empty or the detector is invalid. Layer-zero pruning therefore stays inactive on initial and fallback prefills, and on one-token decode forwards. Timing remains inside the original decoder loop boundaries, including layer-zero compaction. The attention backend, model weights, preprocessing, action generation and selector diagnostics follow the parent runtime.

Pinned sources: [Llama decoder loop](https://github.com/siyuhsu/transformers/blob/2302fce58afa3a4f8461625b1394f9e9c8a7f1ea/src/transformers/models/llama/modeling_llama.py#L1014), [DynamicCache update](https://github.com/siyuhsu/transformers/blob/2302fce58afa3a4f8461625b1394f9e9c8a7f1ea/src/transformers/cache_utils.py#L407).
