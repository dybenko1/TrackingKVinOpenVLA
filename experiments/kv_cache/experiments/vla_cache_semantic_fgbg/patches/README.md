# Official VLA-Cache integration overlay

`apply_integration.py` applies an exact-anchor, idempotent patch to the pinned
official VLA-Cache OpenVLA source (`a4909880573868dee2769343d52e793c0341678b`).
It is intentionally limited to forwarding the cached E3 query embeddings and
installing a passive DINO block-24 hook in `get_vla_action`.

The hook:

1. Reads the normalized spatial patches from the existing policy vision pass
   after the final DINO block and final LayerNorm; it runs no extra DINO pass.
2. Applies the frozen E3 RAW score rule and threshold 0.475, marking the
   complement as candidate background.
3. Calls the unmodified official `task_relevant_selection` and
   `get_layer_mask_schedule` on previous-step attentions.
4. Preserves upstream row-major patch mapping and BOS offset: patch id `p`
   maps to language/cache position `p + 1`, so patches 0..255 map to 1..256.
5. Leaves the first prefill fully fresh and removes the temporary hook after
   the policy call.

The upstream reference clone stays separate from this repository. The patch
requires the pinned custom Transformers fork at runtime; it does not edit or
install Transformers. Every patch anchor must match exactly once, otherwise
the installer fails before changing source.
