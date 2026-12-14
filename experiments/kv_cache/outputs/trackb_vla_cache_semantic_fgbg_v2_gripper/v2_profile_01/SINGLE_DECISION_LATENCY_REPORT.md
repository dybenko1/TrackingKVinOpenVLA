# V2-PROFILE-01 — One live selective decision

## Result and scope

Decision 5 (one-based) of LIBERO Spatial task 4/state 0 used four preceding live decisions to establish the cache and previous attention. Seed 7, ten settling steps, standard center crop, V2 at the frozen source revision `0889080716028aa808af65c3321018e8d4939c57`. The task was to pick up the black bowl in the top drawer and place it on the plate. The wrapper stopped after capturing the target decision and one replay of it, without finishing the episode.

Under THESIS_EXPERIMENT_MANAGEMENT v1.1, the acceptance gate was a real selective decision with a valid detector and reproducible outputs. The action, foreground and gripper masks, background candidates, reuse indices, schedule and hashes for all 64 outgoing K/V tensors matched exactly. The copied incoming state included previous attention. Outgoing attention tensors were not separately hashed. No production source changes, new latency matrix or optimization.

## Tier 1 — synchronized host wall time

| Scope | CPU wall ms | CUDA time | Share of measured path | Implementation |
|---|---:|---:|---:|---|
| Observation preparation before get_action | 6.76 | — | 0.71% | LIBERO runner |
| Image extraction and resize (inside preparation) | 6.53 | — | 0.68% | get_libero_image |
| Policy call including synchronization | 951.98 | — | 99.29% | get_action → get_vla_action |
| E3 score and CPU export (inside policy) | 1.75 | — | 0.18% | integration capture |
| Gripper (inside policy) | 1.50 | — | 0.16% | integration capture and S1 detector |
| Relevance ranking and overlay (inside policy) | 2.46 | — | 0.26% | task_relevant_selection |
| Llama prefill decoder loop (inside policy) | — | 191.32 ms elapsed | 19.95% | inherited LlamaModel.forward |
| Estimated observation preparation + policy | 958.75 | — | 100% | sum of disjoint host intervals |

The estimate ends at the decoded policy action, before runner gripper binarization/inversion and simulator stepping. The outer synchronization before the call and runner bookkeeping are outside the sum. E3 and detector timers cover approximately 3.25 ms combined, with some mask and integration work outside them. These are nested host intervals that include CUDA waits. The upstream CUDA number comes from events around the Llama decoder loop for a multi-row forward, after embeddings and before final LayerNorm, LM head and subsequent decode forwards. It is elapsed stream time, not summed kernel time.

## Tier 2 — traced work on the same input and incoming state

| Annotation | Inclusive host span (ms) | Correlated CUDA work (ms) |
|---|---:|---:|
| Vision total | 145.26 | 29.60 |
| DINO including selector hook | 88.41 | 14.33 |
| Adapted DINO block 24 body | 2.27 | 0.49 |
| SigLIP | 56.40 | 15.22 |
| Multimodal projector | 0.80 | 1.36 |
| Llama prefill | 271.87 | 182.63 |
| Six subsequent Llama forwards | 1488.69 | 524.80 |
| Seven LM-head calls | 1.53 | 10.84 |

The adapted block replaces a block the normal backbone already executes; its measured body is therefore not incremental compute. Relevance, scoring and detector work executed in the DINO hook is incremental relative to the ordinary vision path. Llama ran one selective prefill and six single-token forwards for seven action tokens. The trace and runtime warning confirm manual attention from the attention-output fallback. CUDA work is the sum of device operations correlated to launches inside each host span. Host spans overlap device work and parents overlap their children. The profiler context was 3,211 ms, about 3.37× the unprofiled call, including profiler setup and teardown. Its CPU spans cannot close the production latency budget.

The trace contains 13,512 kernel activities (749.93 ms summed), 104 GPU copies (0.184 ms summed), and 64 recorded CUDA synchronization API calls (10.88 ms summed host duration). A short device copy can still make the calling thread wait for queued work. Allocator API and operator events remain in the trace. Kernel sums are not critical-path intervals. The Tier 1 wall interval has roughly 755 ms outside the explicitly isolated prefill-loop, E3, detector and relevance intervals, using the CUDA loop as a rough attribution only. The trace identifies autoregressive decode as the largest GPU workload in that remainder.

![Profile CUDA work by selected subsystem](device_work.svg)

## Actual selective work and bottlenecks

The semantic mask protected 40 positions and the detector protected nine, eight already semantic foreground. The 215 background candidates became 120 after relevance ranking. Prefill Q, K and V each processed 292 rows at layers 0–1, 227 at layers 2–5, and 177 at layers 6–31. Relative to dense 292-row prefill, the trace shows 3,250 omitted rows per projection across the 32 layers, or 6,500 K and V rows combined. This is a shape-based comparison on the same sequence length. Single-token decode still ran all 32 layers per forward.

Within prefill, the three MLP projections used about 93.58 ms of traced GPU work, more than the four attention projections combined (39.88 ms). MLP down projection alone was about 45.02 ms. These sums are scoped to the prefill module spans. For V2-specific work, the audit's strongest candidates for later study remain diagnostic overlay generation, avoidable exports of full score maps, and repeated host ranking and index conversions. The largest overall workload is the shared autoregressive decoder; selector savings alone cannot remove it.

## Evidence and limitations

The 224 layer-forward records provide module timing and observed shapes for one prefill and six decode forwards. The operator export associates events with the enclosing decoder layer when their host launch can be identified. Functional operations such as RoPE, attention masking, softmax, gathering and residual updates can be inspected in the raw trace but are not separately and unambiguously scoped in the summary. Total attention context by layer, per-operation selector timing, GPU idle attribution, runner action postprocessing, and production critical-path breakdown per operator remain unmeasured. This is one selected observation with one profile replay, so no variance or generalization claim follows.

Model, processor, upstream and fork configuration follow the V2 runtime and V2-VERIFY-01 manifests. The worker loaded the pinned fork and reported the manual attention fallback. GPU telemetry was not captured in the worker log. No competing policy worker was listed at launch. An EGL cleanup exception appeared after successful trace export and parity validation. The worker exited 0.

- [Reference and replay parity](timing.json)
- [Pipeline annotation timings](pipeline_latency_breakdown.csv)
- [Layer module breakdown and measured Q/K/V rows](transformer_layer_breakdown.csv)
- [Selector timers](selector_latency_breakdown.csv)
- [Operator records, gzip CSV](transformer_operator_breakdown.csv.gz)
- [Kineto trace, gzip JSON](trace.json.gz)
- [Worker log](worker.log)
