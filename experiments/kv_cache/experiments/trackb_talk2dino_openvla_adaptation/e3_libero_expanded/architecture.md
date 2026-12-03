# E3 Expanded LIBERO-only architecture

Trainable components are a sidecar copy of OpenVLA DINOv2 ViT-L/14-reg4
block index 23 and the original Talk2DINO projection MLP (512→1024→1024,
Tanh). The policy's native DINO block, final normalization, block-23 output,
fused vision features, projector, and language model remain frozen and are not
replaced. Inputs are the raw 261-token sequence entering block 24: CLS at 0,
registers at 1–4, and 256 spatial positions at 5–260.

The frozen CLIP ViT-B/16 text tower averages the original seven Talk2DINO
templates per independent task-object phrase. Inference queries are scored
independently and combined by maximum; they are not combined into one prompt.

Training combines category grounding, task-union foreground/background, and
cosine feature-preservation objectives at weights 0.35/0.45/0.20. Simulator
labels are fractional 16×16 occupancies. No action labels, policy rollouts,
COCO, BridgeData, Slot Attention, or KV-cache mechanism participates.

This is a task-relative safety segmentation adaptation. It is not an exact
reproduction of the original Talk2DINO training data or a demonstration of
cache safety.
