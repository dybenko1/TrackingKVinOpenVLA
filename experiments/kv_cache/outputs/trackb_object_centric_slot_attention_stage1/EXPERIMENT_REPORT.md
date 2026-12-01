# OpenVLA DINOv2 Object-Centric Slot Attention — Stage 1

## Status

- Pipeline state: **experiment complete; publication recorded in RUN_STATUS.json**; stage: `report and validation artifacts complete`.
- Completed training epochs: **21**; selected development epoch: **11**.
- Checkpoint SHA-256: `c3f7f20e611785c15930afe9d12af6f50a9c6e575d483137f63fcf0f4b5969d9`.
- This is object discovery only. No language projection, foreground classifier, end-effector detector, policy change, KV selection, or KV-cache code was trained or modified.

## Method

The student reuses OpenVLA DINOv2's exact raw 261-token sequence after block index 22. A trainable copy of block index 23 produces the student patch features. A frozen copy of the original OpenVLA block index 23 plus the original final LayerNorm produces the teacher target. The student then uses eight learned 256-dimensional slots, three Slot Attention iterations, and a 16×16 spatial-broadcast MLP decoder. Per-patch decoder masks are softmax-normalized across slots; their weighted feature predictions reconstruct the teacher features. The only training loss is feature MSE. The decoder's inference mask-only path skips feature reconstruction and is checked for mask equivalence.

This adapts the DINOSAUR feature-reconstruction bottleneck. It is **not an exact FT-DINOSAUR reproduction**: only DINO features are reconstructed, blocks 1–23 are frozen, only block 24 is specialized, and the input remains 224×224. The original Oat-VLA/FT-DINOSAUR setup also reconstructs fused DINOv2/SigLIP representations and uses a different multi-stage tuning schedule.

## Dataset and split integrity

- Training target: **16,000 BridgeData V2 images + 8,000 LIBERO images**.
- Development/evaluation: 288 existing LIBERO development frames and 336 prior demonstration-disjoint held-out frames; the old 90-frame paired benchmark and prior 336-frame holdout demos were excluded from training.
- BridgeData uses the official NVIDIA `BridgeData2_LeRobot_v3` conversion at revision `b96f7216e3cff58007884656a81584c857c185ae`, decoded from the single `observation.images.image_0` camera. The deterministic sample contains 16,000 training images from 27 selected video files, spanning 9,171 episodes and 7,326 task strings. The 256-image Bridge diagnostic is file-disjoint but comes from the upstream training split; it has no segmentation labels and is not an official validation split.
- Local LIBERO coverage is 12 task identities across libero_goal, libero_object, libero_spatial and 423 training demonstrations; this is not the complete 90-task LIBERO data collection.
- LIBERO label channels are simulator-derived query/role unions at 16×16, not instance-ID segmentations. Therefore the reported `role/query best overlap` and `FG-ARI proxy` measure correspondence to those available role masks; they are not official instance-level mBO or FG-ARI.
- No ground-truth object masks are available for BridgeData in this run. Bridge results are reconstruction and qualitative slot diagnostics only.

See `bridge_dataset_manifest.json` and `libero_dataset_manifest.json` for trajectory/demo IDs, source hashes and split assignment. Large feature caches and checkpoints remain local and are not included in Git.

## Training

| Completed epochs | Last train MSE | Last dev MSE | Best selected epoch | Best dev role/query overlap | Best dev FG-ARI proxy |
|---:|---:|---:|---:|---:|---:|
| 21 | 0.2302 | 0.1925 | 11 | 0.2605 | 0.0877 |

Effective batch size is 64 with physical batch 16 and accumulation 4. Optimizer: AdamW, block24 LR 1e-5, Slot Attention/decoder LR 4e-4, weight decay 0.01, 5% warmup, cosine decay, gradient clipping 1.0. Every epoch is expected to consume all 24,000 training images exactly once (16,000 BridgeData, 8,000 LIBERO). Development selection uses mean per-image best soft overlap of any slot against present role/query masks, with 0.001 improvement tolerance; oracle-assisted subset metrics are diagnostic and never feed the training loss.

## Object-mask and oracle-subset results

| Split | Images | Mean per-image best role/query overlap | Mean role FG-ARI proxy |
|---|---:|---:|---:|
| development | 288 | 0.2605 | 0.0877 |
| heldout | 336 | 0.2618 | 0.0890 |

Oracle slot selection enumerates all 256 subsets of eight hard slot-ownership labels independently per image, then reports background coverage under foreground-recall constraints of 95%, 98%, and 99%. This uses ground truth per image and is an upper-bound diagnostic, not a deployable model. See `oracle_slot_selection_metrics.json` for both per-image-macro and pooled fractional-patch confusion metrics. It must not be compared as if it were a learned text-conditioned selector.

Per-role overlap tables and visual panels are linked below. `fg_ari_roles_proxy` uses role/query unions as semantic regions; overlapping patches are excluded. Slot utilization, assignment entropy and pairwise soft-mask overlap provide collapse/redundancy diagnostics.

## Reliability, policy preservation, and runtime

- CUDA smoke test: `passed`, physical batch 16, effective batch 64, peak allocated 2259204608 bytes.
- Feature cache: `complete`; block23 `[B,261,1024]`, teacher `[B,256,1024]`, disk FP16, exact sample continuation parity is recorded in `feature_cache_validation.json`.
- Policy parity: `passed`. The standard OpenVLA forward files and parameters are unchanged; the policy's block-23 output remains the exact original cached feature sequence. The adapted block is saved separately and is not installed into the action pathway.
- Object-mask sidecar latency: see `latency_metrics.json`; these are incremental timings for the adapted DINO block, Slot Attention, mask decoder, and full mask-only sidecar, not total OpenVLA inference time.
- OpenVLA action output is not part of this object-discovery training objective. Any parity claim is limited to the explicit policy-path validation recorded in `policy_parity_validation.json`.

## Figures

- [Feature reconstruction training curves](figures/reconstruction_loss.png)
- [Development object-mask diagnostics](figures/development_object_mask_metrics.png)
- [Oracle subset development coverage](figures/oracle_slot_coverage_development.png)
- [LIBERO development gallery](figures/development/)
- [LIBERO held-out gallery](figures/heldout/)
- [BridgeData held-out qualitative gallery](figures/bridge_heldout/)

## Interpretation

The result can support a subsequent experiment only if object masks are coherent and development/held-out behavior is stable. Low reconstruction error alone is not evidence of object discovery. Role-union overlap is an imperfect proxy and does not establish instance segmentation or language grounding. The per-image oracle subset is intentionally optimistic and gives access to labels unavailable at deployment. No conclusion about task-relative foreground/background classification, selective KV reuse, action success, or inference acceleration follows from this phase.

## Reproduction

The resumable worker runs from the restart-policy-protected existing Docker container as a detached `docker exec -d` process; this container does not have tmux installed. A host-side supervisor waits for terminal status and performs authenticated Git publication without mounting SSH keys into Docker. Inspect `RUN_STATUS.json`, `logs/pipeline.log`, and `logs/host_publish_supervisor.log`. To resume after failure, use the same `pipeline.sh` command; downloaded official shards, completed data manifests, FP16 feature caches, done flags, and epoch checkpoints are reused or resumed.
