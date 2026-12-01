# OpenVLA DINOv2 Object-Centric Slot Attention — Stage 1

This isolated package captures the OpenVLA DINOv2 block-23 sequence, reconstructs the frozen original block-24 output through an eight-slot bottleneck, and evaluates the resulting masks on held-out LIBERO role masks. It does not change OpenVLA inference or use labels in the training loss.

Run `pipeline.sh` inside the validated `trackb-v1-coco-object-20261126` container. The pipeline is idempotent across stages: BridgeData official TFDS train shards are resumable, LIBERO demo assignments are deterministic, feature arrays use flushed completion flags, and training resumes from `checkpoints/latest.pt` with model, optimizer, scheduler step, and RNG states.

The final report and compact artifacts are under `experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1/`. Raw images, feature caches, and checkpoints are stored in the ignored persistent cache `/opt/openvla/cache/datasets/object_centric_slot_attention_stage1/`.

The validated container has Docker restart policy `unless-stopped` but no tmux. The detached worker is started with `docker exec -d`; a host-side supervisor performs GitHub publication using host SSH credentials. SSH keys and the Docker socket are not mounted into the container.

Monitor from the host:

```bash
cat /home/oscar/projects/TrackingKVinOpenVLA/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1/RUN_STATUS.json
tail -f /home/oscar/projects/TrackingKVinOpenVLA/openvla/cache/worktrees/trackb-dense-grounding-v2/experiments/kv_cache/outputs/trackb_object_centric_slot_attention_stage1/logs/pipeline.log
```

Resume through the existing container:

```bash
docker exec -d trackb-v1-coco-object-20261126 bash -lc 'cd /opt/openvla/cache/worktrees/trackb-dense-grounding-v2 && bash experiments/kv_cache/experiments/trackb_object_centric_slot_attention_stage1/pipeline.sh'
```
