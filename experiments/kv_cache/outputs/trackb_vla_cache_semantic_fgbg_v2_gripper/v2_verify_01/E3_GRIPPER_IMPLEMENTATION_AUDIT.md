# V2-VERIFY-01 — E3 and gripper candidate selection

Independent verification by Agent 2. Source pinned at V2 commit `0889080716028aa808af65c3321018e8d4939c57`. Experiment source references below are under `experiments/kv_cache/experiments/`.

```mermaid
flowchart LR
 I[Policy image] --> D[Existing DINO forward with adapted block 24]
 D --> N[Final LayerNorm and spatial tokens 5 through 260]
 N --> E[E3 query cosine and sigmoid]
 N --> G[S1 keypoint and confidence]
 Q[Cached projected task queries] --> E
 E --> B[Semantic BG minus gripper protection]
 G --> B
 G --> F[Invalid detection clears reuse]
 B --> A[Exclude top 120 previous-attention patches]
 A --> L[Sorted patch IDs plus 1]
 L --> S[Upstream adaptive pruning and cache execution]
```

## E3 source and runtime identity

- `vla_cache_semantic_fgbg/e3_runtime.py::load_e3_runtime` checks epoch 26, verifies checkpoint digests and strictly loads the adapted block into index 23 of the existing OpenVLA DINO. The checkpoint hash independently matched the host payload and runtime manifest at `7ee1fe84b9cec2220d5a7bd3d9c5e3eb2c3a05e9b54679d0e065e671ed8564b4`. The parent experiment report omits the final **4**. CLIP is OpenAI ViT-B/16, pinned to `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`.
- `e3_runtime.py::projected_queries_for_task` follows `e3_global_hybrid_r5/run.py::query_manifest` using `instruction_phrases` and the original seven templates. The parser appends arm and gripper queries. Per instruction, raw 512-D CLIP embeddings are averaged per phrase before the frozen shared 512 → 1024 → Tanh → 1024 projection and L2 normalization. The projected independent queries are cached by instruction for the lifetime of that runtime. The detector generates no extra text.
- `integration.py::install_e3_selection_hook.capture` asserts one native block 24 call and output `[1,261,1024]`. It applies final DINO LayerNorm and excludes CLS and four registers, yielding row-major `[256,1024]`, consistent with `e3_bg_streak5.py::E3Block24Tap`. `e3_selector.py::raw_query_scores` normalizes patches in FP32 and computes sigmoid of the dot product with already normalized queries. Global FG is max query probability ≥0.475. Original `run.py::raw_maps` uses einsum for the equivalent operation. Exact historical score/mask parity near the threshold remains unmeasured. V2 smoke establishes runtime behavior, not matched-reference score parity.
- The loaded `libero_utils.py::get_libero_image` uses a 180° RGB rotation and resize. `openvla_utils.py::get_vla_action` applies the original configured center crop. Both selectors consume the same resulting policy patch grid. There is no independent detector resize/crop. This supports selector indexing and pixel-coordinate construction, not oracle-mask alignment or ground-truth keypoint accuracy across the rollout frames.

## S1 gripper and combined mask

`gripper_runtime.py::load_gripper_detector` verifies both the manifest and payload against `89c1cda35d59f4bed720c63b76100c969df3650fee22c630a384c0cf07fb255f`. The actual host file matched. The original S1 `gripper_relevance_ablation.py::GripperKeypointHead` is loaded strictly, frozen and evaluated on `[1,256,1024]` LayerNormed block 24 patches. The FP32 head uses its own learned LayerNorm, linear 1024→256, GELU and linear 256→1. Its decoder softmaxes across 256 cells. Confidence is the peak probability and x/y are expectations over 14-pixel patch centers in 224×224 policy geometry. The production cutoff is 0.10108617693185806. Coordinates and confidence must be finite.

The shared `gripper_protection_mask` floors y/14 and x/14 into row and column, clips to 0–15 and protects radius one without wraparound. Candidates are the complement of semantic FG OR gripper protection, with overlapping protection counted once for eligibility. Failed detection yields zero candidates. On a reuse-eligible call no surviving candidates clears both LLM reuse controls and sets the full-refresh flag. The same flag is used when relevance filtering exhausts the candidate set, so it cannot by itself identify a detector failure. On the initial decision there is no reuse, although E3 and detector diagnostics execute.

Loaded upstream `experiments/robot/vla_cache_utils.py::task_relevant_selection` uses previous-decision layer 15 attention. It averages heads and selected text query rows, takes the top 120 across the full visual grid, subtracts those from candidates, and converts the remaining sorted IDs to language positions by adding 1 for BOS. This is a global ranking with fixed top-k. The upstream adaptive schedule and pruning still determine physical reuse. `integration.py::validate_selection_trace` tests exact candidate construction, gripper exclusion and a final index range of 1–256.

The inspected `integration.py`, `e3_runtime.py` and `gripper_runtime.py` hashes match the parent runtime manifest. Existing positive CUDA smoke verifies one native capture, exact first-call decoded action parity, nine protected cells, their exclusion and real projection omissions. The forced-confidence smoke verifies full projection parity on fallback. The regression recorded 1,261 valid detections and no detector fallback. Detector validity measures confidence, not accuracy. This audit reused those checks and the existing 13 passing focused tests.

## Efficiency

No second vision forward is introduced. CLIP and projection are cached per instruction. Model loading is setup work. The report measured 1.85 ms mean score/copy, 1.52 ms detector and 2.45 ms relevance selection. These timers include transfers and some diagnostics and have different execution conditions. Aged matched replay measured V2 minus V1 at +1.67 ms (95% scenario-clustered interval −5.83 to 9.17 ms).

| Rank | Executed operation and frequency | Opportunity and equivalence risk |
|---|---|---|
| 1 | Upstream `task_relevant_selection` draws five patch groups onto an RGBA image, including Python rectangle loops, each reuse-eligible call. | Defer overlay rendering to diagnostics. Candidate selection requires only the ranked IDs. Preserve artifacts where expected. |
| 2 | `integration.py::capture` transfers the entire score matrix and foreground vector to CPU and makes NumPy copies on each call. It separately transfers center and confidence. `e3_selector.py::raw_query_scores` uses CUDA scalar truth checks on finite reductions. | Keep only required production exports or combine transfers while preserving finite rejection, FP32 scores and exact comparisons. Re-time because synchronization can move between components. |
| 3 | Upstream `token_attention_merge` transfers attention scores to CPU. `get_top_attention_patches` then converts CPU data, resizes 16×16 to 16×16 and sorts 256 Python pairs on each reuse-eligible call. | Remove identity operations and consider equivalent ranking. Validate row-major stable tie ordering at rank 120 and previous-decision attention identity. |
| 4 | `integration.py::capture` builds semantic BG indices then recomputes after gripper exclusion. `validate_selection_trace` repeats membership work; relevance setup uploads another index tensor. | Construct once and reduce representation churn after demonstrating exact mask and schedule parity. Preserve fail-closed invariants. |
| 5 | `GripperKeypointHead.decode` constructs coordinate ranges and meshgrid each detection. | Cache fixed coordinate tensors with the same dtype and device. E3 cosine normalization and S1's learned LayerNorm have distinct semantics and should be preserved. |

The candidate implementation matches its specified formula and interface, and the tested gripper and fallback invariants hold. Numerical parity on matched historical E3 observations and ground-truth gripper coverage remain open. These are limits on cross-runtime and detector quality claims. Before timing any leaner implementation, verify that it returns the same candidates and layer schedule on ordinary, tied, empty and failed-detector inputs.
