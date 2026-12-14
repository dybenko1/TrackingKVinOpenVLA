# V2-VERIFY-01 · Inference pipeline comparison

Independent architecture review · Agent 1

V2 preserves the inherited policy, transformer and cache algorithms. It changes candidate selection, adds selector instrumentation inside the existing vision forward, and can force a refresh on invalid detector confidence. Different masks change hidden row counts and may affect attention and later schedules. No detector fallback occurred in the V2 closed-loop run.

```mermaid
flowchart LR
  O[RGB and instruction] --> P[Crop, resize, tokenize]
  P --> V[DINO and SigLIP]
  P --> S[Prior-image RGB stability]
  S --> R[Prior attention filters candidates]
  V --> M[Project vision into prompt]
  R --> L[Entropy schedule and Llama prefill]
  M --> L
  L --> A[Greedy action decoding]
  A --> C[Retain cropped K/V and prefill attention]
```

```mermaid
flowchart LR
  O[RGB and instruction] --> P[Crop, resize, tokenize]
  P --> V[DINO and SigLIP]
  V --> H[Passive final DINO block hook]
  H --> S[Semantic background minus 3x3 gripper]
  S --> R[Prior attention filters candidates]
  V --> M[Project vision into prompt]
  R --> L[Entropy schedule and Llama prefill]
  M --> L
  H --> F[Invalid detection clears old cache]
  F --> L
  L --> A[Greedy action decoding]
  A --> C[Retain cropped K/V and prefill attention]
```

V0 is shown first. Both start with full prefill at episode reset. V2 captures features and computes detector/semantic diagnostics on that first prefill, and cannot reuse without prior K/V and attention.

| Stage | Implementation and data | V0 vs V2 |
|---|---|---|
| Observation | VLA-Cache `src/openvla/experiments/robot/libero/run_libero_eval.py` owns observation and episode state. `robot_utils.py:get_action` dispatches to `openvla_utils.py:get_vla_action`. CPU RGB to PIL, center crop with area scale 0.9 when enabled, RGB processing and instruction tokenization. CUDA inputs include [1,T] integer IDs and BF16 [1,6,224,224] pixels. | Shared. V2 forwards selector configuration and cached projected queries. |
| Vision and fusion | `prismatic/extern/hf/modeling_prismatic.py:PrismaticVisionBackbone.forward` splits channels and concatenates native penultimate DINO [1,256,1024] and SigLIP [1,256,1152] to [1,256,2176]. `PrismaticProjector.forward` produces [1,256,4096]. Multimodal forward inserts visual rows after the first text token. | V2 hooks normalized final DINO patches [1,256,1024] on the existing forward. The policy still receives the penultimate path. Smoke measured one DINO capture per observation. |
| Candidate selection | V0 uses `vla_cache_utils.py:find_static_patches` with top_k=130 and cosine threshold 0.996. V2 uses `integration.py:install_e3_selection_hook` with cached projected queries, sigmoid cosine at 0.475 and a clipped detector 3×3 exclusion. | Intended intervention. The V2 hook, score transfer and validation are added operations. |
| Relevance | `vla_cache_utils.py:task_relevant_selection` uses previous prefill layer index 15, averages heads and text-query rows in positions [257,292), removes global top 120 visual positions, and sorts surviving patch indices after adding one. It also draws an overlay. | Shared algorithm and settings. V0 runs it before vision. V2 calls it from the hook before Llama. |
| Schedule | `get_layer_mask_schedule` normalizes attention entropy and smooths upward reuse changes by 0.55, returning float32 proportions on device. | Shared algorithm. Prior attention can change as a consequence of selection and trajectory. |
| Hidden rows and projections | Fork `models/llama/modeling_llama.py:LlamaModel.forward` handles selective prefill at zero-based layers [2,6,9,11]. It takes a scheduled prefix of candidates with a minimum of one when active, filters hidden and query-mask rows, retains original positions for RoPE and carries reduced rows into later layers. Q, K, V, attention query rows and MLP operate on remaining rows. With 32 heads of width 128, query shape is [1,32,Q,128], with Q determined by remaining rows. | Same implementation. Shapes and executed work naturally depend on masks. |
| Backend and storage | Both request attention outputs. `LlamaSdpaAttention.forward` falls back to manual attention for that request despite SDPA configuration. Fork `cache_utils.py:DynamicCache.update` updates newly computed K/V by position and retains past rows, distinguishing single-token decode. The decoder contains inherited synchronization. | Cache-class support declaration is an interface adaptation. V2 sets a one-shot flag to clear incoming K/V before Llama when detection is invalid. |
| Action and carry | `OpenVLAForActionPrediction.predict_action` appends token 29871 when needed and greedily generates the action dimension, normally seven tokens. It maps IDs into action bins, unnormalizes, crops generated entries from K/V and stores first-step prefill attention. Runner resets persistent state per episode. | Same decode and state format. V2 adds trace fields and a fallback refresh branch. |

Full prefill excludes cross-decision reuse. Action decoding still uses its normal within-call cache. K/V omission in published smoke is measured on the actual projections. Individual token source steps are unavailable in inherited telemetry. No unintended transformer, cache update or action-decoding change was identified. Current source matches the documented runtime identities, with historical per-file gaps specified in the lineage. Reuse equivalence is neither expected nor implied by fresh decoded-action parity.
