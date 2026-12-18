# V2-GEN-01 execution plan

## Implementation and entry points

- Reuse `experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_mem_01/passive_runner.py` as the episode/runtime reference; adapt only the new V2-GEN-01 runner for suite/task/state/arm selection, official horizons, atomic episode ledgers and resumability.
- Reuse V2 sources `e3_runtime.py`, `e3_selector.py`, `gripper_runtime.py`, `integration.py`; V0 source revision is pinned to VLA-Cache commit `a4909880573868dee2769343d52e793c0341678b` with Transformers fork `2302fce58afa3a4f8461625b1394f9e9c8a7f1ea`.
- Reuse OpenVLA `experiments/robot/libero/run_libero_eval.py` suite task lists/horizons and current local LIBERO assets. Do not edit shared production inference files; use an isolated harness.
- Checkpoint IDs: `openvla/openvla-7b-finetuned-libero-spatial`, `...-object`, `...-goal`, `...-10`; revision hashes frozen in `checkpoint_manifest.json` after download and content verification. One checkpoint per suite, identical among F0/V0/V2 within that suite.

## Planned calls and phases

- 600 closed-loop episodes = 200 matched scenario triplets, 50 episodes per arm per suite. Scenario decision upper bound is 66,000 decisions per arm / 198,000 total at published suite horizons.
- Preflight includes one bounded episode-smoke per suite per arm (12 episodes maximum); these are validation and are not part of the 600-scenario primary ledger. Smoke uses manifest scenarios but separate outputs, and is excluded from statistics.
- MEM-02 references: max 4 fresh-reference calls per V2 episode × 200 = 800 calls, deduplicating fixed indices 10/40/80 with the first high-drift aged-cache event. Fixed and event samples are labeled separately. No reference forward mutates active policy/cache/RNG. Optional replay is not planned unless snapshots cannot support age validation, and any such calls are counted separately before launch.

## Cache/error methodology

- Keep actual V2 run K/V source decision and per-layer age as the source of truth. Sample V2 decisions at 10/40/80 plus first qualifying event (source-relative DINO cosine distance > frozen `0.05570436269044876`, incoming age ≥10 for a currently eligible reused patch).
- Snapshot the incoming actual cache before policy mutation; independently restore it for parity checks. For error, build an isolated fresh reference using the identical observation/instruction/checkpoint/precision/backend and absolute positions; compare incoming retained K/V and hypothetical-reuse incoming K/V against fresh reference at matching positions for layers 0,2,6,9,11,15,31. Do not use the concurrent F0 episode as reference or synthesize stale cache.
- Capture token IDs, decoded action and action logits from reference and policy for MEM-02E. Reference work runs outside active policy state and cannot call environment step.

## Validation / gates

1. Freeze scenario manifest, suite checkpoint/norm hashes, import/source hashes, container/runtime, model config, E3/S1 hashes and clean output roots.
2. Audit all 40 tokenized instructions, especially task query window `[257,292)`, truncation, image positions and sequence lengths. Document all affected cases; do not alter algorithm or remove tasks.
3. Smoke all arms on every suite; verify exact config/checkpoint and action normalization per suite.
4. V2 passive instrumentation parity: bootstrap, consecutive selective, aged source, fallback; compare actions/tokens, semantic and gripper masks, global top-120 relevance, layer schedule, absolute positions, outgoing cache and previous attention from independently restored states. Verify projection rows with actual layer inputs.
5. Reference isolation: snapshot policy/cache/selector/relevance/RNG/action state before references and confirm unchanged afterward.
6. Storage: at least 80 GB free; atomic per-episode writes, append-only history, checksums, restart at episode boundaries.
7. Independent reviewer checks model identity, sampling, normalization, source/caching parity, statistics and output completeness before publication.

## Agents and actual concurrency

- Lead: integration, shared contracts, GPU queue, orchestration and publication.
- Cross-suite harness agent: owns only `v2_gen_01/gen01_runner.py`; CPU/source work only.
- Temporal analysis agent: owns only `v2_mem_02/analyze_mem02_temporal.py` and its tests; CPU only.
- Spatial/relevance analysis agent: owns only `v2_mem_02/analyze_mem02_spatial.py` and its tests; CPU only.
- Independent validator: completed read-only audit of fairness/provenance. No agent owns shared production files. Source/analysis can run concurrently; all model loading and GPU benchmarks remain serial.

## Recovery, stop and acceptance rules

- Resume skips only episodes whose atomic JSON and required artifacts pass schema/checksum validation. Never overwrite or silently retry completed policy failures.
- Retry infrastructure failures at most twice from the same suite/task/state/seed after recording both errors; simulator/policy failures remain outcomes.
- Stop an arm/suite on checkpoint/norm mismatch, instrumented-vs-uninstrumented policy mismatch, reference-state mutation, incomplete cache provenance, nonfinite outputs, or insufficient disk. Preserve valid prior episodes; do not reinterpret them as a complete suite.
- Accept V2 non-inferiority only under both predeclared −5 pp lower-bound criteria; this is not a speed claim. Report failures, uncertainty, per-suite regressions (investigate ≥10 pp losses), and no equivalent/generalization language if CI crosses margin.
