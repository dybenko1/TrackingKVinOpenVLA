# Level 2 Prefill Execution Diagnosis

## Finding

The saved C2 execution records prove that active hidden/query rows and K/V projection rows are physically reduced in the patched decoder, while the complete key/value context is preserved. The artifacts do **not** include synchronized Llama-prefill timing, CUDA event timings, or a kernel profile. Therefore whether the Level 2 schedule accelerates prefill itself, and which operators absorb its theoretical savings, remains unresolved.

## Execution path from source

`HiddenStateSkipContext` wraps all 32 Llama decoder layer forwards for the prefill. Each layer: input-normalizes active rows; computes Q for all active rows; gathers RoPE cosine/sine using absolute positions; gathers only mandatory fresh hidden rows for K and V projection; merges fresh K/V into the full source context; builds an absolute-position rectangular causal mask; calls the Transformers SDPA interface with active Q and full K/V; computes output projection/residual/post-attention norm and MLP on active rows; then compacts hidden rows at scheduled boundaries. Generation calls delegate to the unmodified original layer forward with one decode row.

C2 boundary schedule: after blocks 2/6/9/11, cumulative 25/50/75/100% of the eligible reuse candidates are removed. The hidden-state reduction is monotonic. K/V context length remains full; RoPE positions are based on original indices.

## Quantitative evidence

| Metric | C2 result | Evidence kind |
|---|---:|---|
| Episodes | 9 scenarios | Completed evaluation |
| Success | 8/9 | Closed-loop |
| Mean policy latency | 958.55 ms | End-to-end measured |
| Mean reuse | 49.35% | Actual visual K/V reuse |
| Mean hidden-query reduction | 33.04% | Recorded active rows |
| Estimated total matmul FLOPs saved vs Fresh | 34.85% | Shape-based estimate |
| K/V context rows | 288.9 average | Recorded tensor shape, unchanged full context |
| Active query rows, layers 0–2 | 288.95 mean | Recorded tensor shape |
| Active query rows, layers 12–31 | 162.03 mean | Recorded tensor shape |

C2 was 105.38 ms / 12.35% above B0 Fresh, and 10.24 ms / 1.06% below B3 in the reported mean closed-loop latency. These arms are not matched-input prefill measurements; do not conclude that C2 prefill is faster/slower from them.

## Kernel/backend status

The C2 source checks `attn.config._attn_implementation == "sdpa"` and routes through `ALL_ATTENTION_FUNCTIONS["sdpa"]`. This identifies the Transformers attention interface only. No saved trace identifies whether PyTorch dispatched a math, memory-efficient, flash-like, or other device kernel on Jetson. B0/B1/B2/B3 dispatch choices likewise are not preserved. GEMM kernel shapes are inferable from row counts and model dimensions, but throughput and Tensor Core utilization are not recorded. The requested profiler conclusions cannot be made without live GPU trace evidence.

## Bottleneck interpretation

Confirmed remaining work includes full K/V context reads for attention, non-removable text/CLS rows, generation calls, per-boundary `torch.isin` and `index_select` compaction, absolute-position mask construction, and cache merge. These operations are visible in source; their latency contributions are unmeasured. Small/dynamic GEMM inefficiency and SDPA fallback are plausible, but unverified. Thus 34.85% model-estimated FLOP savings not yielding an end-to-end speedup is not a paradox: fixed vision/decoding/runtime work, full-context attention, and data movement remain, and FLOP-to-time efficiency varies. Which factor dominates is unknown.

## Matched timing run (completed)

On the same 36-image manifest, synchronized wall and CUDA-event Llama-prefill timing measured Fresh 852.58 ms wall / 239.25 ms prefill, B3 939.49 / 317.77, and C2 928.54 / 311.72. C2−B3 paired mean was −10.96 ms wall and −6.06 ms prefill; C2−Fresh was +75.95 ms wall and +72.47 ms prefill. The B2-only arm on the same manifest measured 866.50 ms wall / 251.23 ms prefill; paired with Fresh it was +13.92 / +11.98 ms. These timings use a common rebuilt full-prefill anchor, fixed saved masks, prior relevance outside the timed interval, and exclude aged-cache trajectory semantics. They do not provide a per-layer/operator breakdown.

## Minimal matched diagnostic

On Jetson with exclusive GPU access: use the same saved observation, prompt, source K/V, fresh mask, BF16 runtime and cache state for B3 and C2; warm up; alternate run order; synchronize only at production timing boundaries; report paired latency and prefill-only time. Then collect a separate profiler trace for one representative run per arm with per-layer Q/K/V/O/MLP, mask/compaction, SDPA dispatch, and cache-update spans. Record GPU telemetry and instrumentation overhead. Use ~36 paired observations for stable aggregate comparisons.

## Constraints and unresolved questions

No source/runtime configuration or checkpoint was changed. The matched GPU runs were later executed through elevated access to the validated Docker container after the initial shell-only access failure. The exact CUDA/PyTorch SDPA kernel, prefill-only latency, component contributions, GEMM occupancy/utilization, and whether C2 should be based on B2 or B3 remain unresolved.
