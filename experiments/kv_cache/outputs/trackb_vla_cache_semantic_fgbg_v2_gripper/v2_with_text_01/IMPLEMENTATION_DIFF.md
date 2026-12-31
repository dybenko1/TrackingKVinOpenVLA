# Implementation diff

## New code
- `experiments/kv_cache/experiments/vla_cache_semantic_fgbg/v2_with_text_01/text_kv_reuse.py` installs instance-local K/V projection wrappers on only the first 5, 10, or 20 decoder layers. It caches the actual text suffix projection outputs from the last refresh and computes only the current non-text rows on reuse. The original attention forward performs RoPE, cache update, attention, and output projection unchanged.
- `text_runner.py` adapts the established V2 episode runner to four frozen arms and adds per-decision text source, age, projection-row and timing records. It binds the already validated pinned VLA-Cache model methods. Eager/manual attention is selected locally in this runner so task relevance remains available.
- `test_text_kv_reuse.py` validates projection-row skipping, suffix assembly, five-decision scheduling, fallback-cycle restart, and decode-token bypass.

## Unchanged mechanisms
V2 E3 semantic foreground, gripper protection, task-relevance ranking, previous-attention input, layer-adaptive visual schedule, visual token positions, full Q computation, action decoding, and all checkpoints remain the scientific parent behavior.

## Added local loader behavior
The shared `get_vla()` utility hard-codes FlashAttention 2. The new runner uses the same registered model classes, checkpoint, BF16 precision and norm statistics but passes `attn_implementation="eager"`, which is the manual path required by this protocol. No production helper or checkpoint weights are changed.

## Projection and diagnostic accounting
At a selected layer, a refresh computes K and V over the complete actual prefill sequence and stores only text suffix projection rows before RoPE. At a reuse decision the wrappers call the original projection modules on the non-text prefix only, then concatenate the already stored text suffix. This omits the selected text K and V linear-projection rows. Text hidden-state construction, Q projection, RoPE, attention, attention context/output projection, MLP, current visual-token projections, task relevance and autoregressive action-token decoding still execute normally. No extra projection call is added to a timed production decision. Python wrapper, source validation and concatenation costs remain in the policy-call latency and are separately summarized using host wrapper timings. The diagnostic fresh projection and fresh-text action replay are executed after the primary timing boundary.
