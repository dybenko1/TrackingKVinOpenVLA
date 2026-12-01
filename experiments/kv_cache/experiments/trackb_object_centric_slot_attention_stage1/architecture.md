# Stage 1 architecture

The frozen teacher and student receive the same raw `[B,261,1024]` sequence captured after OpenVLA DINOv2 block 23. The teacher applies the original OpenVLA block 24 and frozen final LayerNorm, then supplies the 256 patch targets. The student uses a trainable copy of block 24, the same frozen final LayerNorm, 8-slot / 256-dimensional / 3-iteration Slot Attention, and a spatial-broadcast MLP decoder on a 16×16 coordinate grid.

The decoder predicts an independent 1024-dimensional feature vector and one mask logit per slot and patch. Softmax over slots makes mask weights sum to one at every patch. The reconstructed patch is the mask-weighted sum of slot feature predictions. There is no patch-feature shortcut from the student encoder to the reconstruction output. The sole optimization target is mean-squared feature reconstruction; segmentation and language labels never enter training.

This follows DINOSAUR's frozen-feature reconstruction and Slot Attention bottleneck at a high level. It is not an exact FT-DINOSAUR reproduction: this design uses OpenVLA's DINO-only representation, freezes blocks 1–23, specializes only block 24, runs at 224×224, and does not reconstruct fused DINOv2+SigLIP features or reproduce FT-DINOSAUR's multi-stage high-resolution schedule.

## Data split guardrails

LIBERO data is partitioned by complete HDF5 demonstration. All demos selected for the existing 90-frame paired benchmark and the prior 336-frame holdout are excluded from training. Existing development demos are reserved for checkpoint selection. Existing holdout demos remain evaluation-only. BridgeData samples come only from the official TFDS `train` split and are split at complete trajectory/episode level; the official TFDS `val` split is not used for training.

The available local LIBERO HDF5 set contains 12 task identities across Spatial, Object, and Goal. It does not contain the full 90-task demonstration collection. This limitation will be included in the dataset manifest and report.
