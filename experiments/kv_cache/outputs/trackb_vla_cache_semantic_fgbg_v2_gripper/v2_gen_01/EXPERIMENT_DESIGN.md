# V2-GEN-01 — Cross-suite policy generalization

- Protocol: `THESIS_EXPERIMENT_MANAGEMENT.md` v1.1 (read from Box file `2642300128129` on 2026-12-16).
- Parent: frozen V2-E3-Gripper; reference source commit `0889080716028aa808af65c3321018e8d4939c57`; MEM-01 publication `b4c19b5087d206094f67196fadecc0f52f2f4603`.
- Arms: F0 fresh OpenVLA, V0 original VLA-Cache, V2 frozen E3-Gripper with the original adaptive schedule. No selector/model/cache changes.
- Matrix: Spatial/Object/Goal/Long × 10 tasks × 5 matched states × 3 arms = 600 episodes. Seed 7; horizons 220/280/300/520; reset all state per episode. Exclude prior Spatial `(task,state)` pairs `(4,0..2),(5,0..2),(7,0..2)` from new sampling.
- Sample five state IDs without replacement per task using seed 7, then hold the manifest fixed across all arms. The task/state is the pairing unit; trajectories diverge after the first action.
- Decision criterion: one-sided 95% lower confidence bounds for V2−F0 and V2−V0 both exceed −5 percentage points using 20,000 paired task-cluster bootstrap resamples within suite. Otherwise classify as inconclusive or inferior; no tuning/reruns based on outcomes.
- Runtime controls: same official suite-specific checkpoint, processor, and action-normalization statistics across arms within each suite. Official VLA-Cache source/fork pins and all checkpoint/stat hashes are recorded in the campaign manifest. The V2 semantic E3 and S1 detector stay frozen at their verified SHA-256 values.
- Known concern: V2's E3 projection was adapted using Spatial data; applying it to the official other-suite policy checkpoints is a frozen cross-suite transfer test. Report that transfer explicitly.
- Failure policy: task failures count as failures. Only infrastructure-invalid episodes may be retried under a predeclared rule; retain original record and retry linkage.
- Scope: no LIBERO-90, no checkpoint/threshold/selector tuning, no KEEP mechanisms.

## Preflight discrepancy to resolve

The prior host audit found only the Spatial checkpoint cached. Official Object, Goal and Long repositories are available at pinned model revisions; download and verify them before the benchmark. Verify `norm_stats` contains the exact suite key in each checkpoint. If any official checkpoint or matching normalization is unavailable, do not substitute Spatial statistics or another checkpoint; mark the affected suites blocked and retain completed valid suites.
