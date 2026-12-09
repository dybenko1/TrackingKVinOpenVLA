# CEO-V2 F0 Amendment 2 — Execution under THESIS_EXPERIMENT_MANAGEMENT.md v1.1

**Date:** 2026-12-09 UTC
**Protocol:** Box file `2642300128129`, version 1.1
**Branch baseline:** `470f0406f971538841e1d86baab514fc78cf1711`
**Scope:** Operational scheduling only. All F0 scientific controls, validation gates, experiment dependencies, and measurement acceptance criteria remain in force.

## Scheduling correction

Version 1.1 supersedes the formal exclusive GPU reservation/window language in the initial F0 plan and Amendment 1. GPU work remains serialized on the Jetson, but a formal reservation is not a prerequisite. Before each GPU package, inspect active host and container processes, Docker resource use, and `tegrastats`; proceed when no competing GPU workload is present and the authorized container is available. Pause if a competing GPU workload or an applicable laboratory policy requires coordination. Do not signal other users, alter Docker permissions, or change system security settings.

## Verified host snapshot before F2

- Host/user: `ubuntu`, Linux account `oscar` (UID 2011), in `docker` and `video` groups.
- Docker context: `default`; the existing Docker container is accessible with the authorized Docker command context.
- Existing container: `trackb-v1-coco-object-20261126`; image `openvla-talk2dino-siglip:20261116`; immutable image ID `sha256:c86805fdb29ae95aa84f146246bc0b4351230ae9524cb77084866fb497e29db7`.
- Existing mounts: repository at `/opt/openvla`, LIBERO at `/opt/LIBERO`, robosuite at `/opt/robosuite`, and `/tmp` mounted.
- Container resource snapshot: 7.415 GiB of 61.37 GiB memory, 0.00% CPU. Its live process is the long-lived container command; old defunct Python children are zombies, not running workers.
- Host process inspection found no active benchmark, model, CUDA, or `probe_aj2.py` process. Another user's VPN/editor sessions are present at low CPU use; no GPU workload was visible. Do not treat the other user's editor session as a conflict unless actual GPU work begins or laboratory policy says otherwise.
- `tegrastats` reported `GR3D_FREQ 0%` across four samples, RAM 14.8/62.8 GiB, and temperature about 46.6 °C. This is a contemporaneous idle check, not a guarantee that the device will remain idle; repeat before each GPU phase.
- Persistent `/home` storage has approximately 699 GiB free. No container was restarted or replaced, no system setting or Docker permission was changed, and no unrelated process was interrupted.

## Execution and preservation

Use the existing container, mounted worktree, `/opt/venv/bin/python`, saved B2/B3 observations, current E3 checkpoint, current runner, and existing status/history files. GPU jobs are sequential. Smoke and benchmark outputs must use new immutable CEO-V2 F2/F3 run directories; existing A–D results and prior Level 1/2 outputs are not overwritten. Keep host-injected source commit, dirty-diff hash, container/image identity, and in-process loaded-module/checkpoint/cache provenance. Continue to apply the existing F0 parity, behavioral, latency, and stopping rules. No extra GPU reservation system, generic run registry, or new approval gate is introduced.

## Current state

The published F1 CPU implementation and its 32 passing tests are preserved. The 36-pair CPU preflight remains valid, including its documented single historical source-step mismatch. The previous `waiting_for_explicit_exclusive_gpu_window` status is superseded by this amendment and the live preflight snapshot above. Live CUDA validation and measured F2 provenance have not yet been claimed in this amendment.
