# Visual Segmentation Audit — Object-Centric Slot Attention Stage 1

## Scope and provenance

This is a frozen, CPU-only visualization and diagnostic pass. It uses the epoch-11 best development checkpoint's previously saved output masks. It does not rerun DINO or Slot Attention, modify weights, or perform training. Checkpoint SHA-256: `c3f7f20e611785c15930afe9d12af6f50a9c6e575d483137f63fcf0f4b5969d9`.

The gallery contains 48 examples: 12 original development, 12 original held-out, 12 original BridgeData gallery images, plus 12 additional held-out LIBERO examples selected by fixed low/median/high quantile anchors of the existing `role_best_overlap_mean` metric (four per stratum). Selection is independent of newly rendered predictions; exact IDs, scores, hashes, and source artifacts are in `gallery_manifest.json` and `gallery_manifest.csv`.

## What each panel shows

Hard ownership is `argmax` over the eight decoder masks on the native 16×16 grid. RGB preservation uses nearest-neighbor enlargement only for display; no pixel-level segmentation quality is claimed. Soft masks are shown separately at a fixed [0,1] scale.

LIBERO masks are simulator-derived task-role/query unions. They are not necessarily individual physical instance annotations. BridgeData has no segmentation labels, so it has no oracle/object-correspondence panels or segmentation metrics.

## Object-role correspondence

For each available nonempty LIBERO role/query channel, the report selects the slot with maximum soft IoU. Hard IoU, precision and recall use 16×16 `argmax` ownership and a 0.5 fractional occupancy cutoff. These are role/query correspondence diagnostics, not instance segmentation scores.

| Role/query channel | Positive / total query channels | Empty channels | Mean best soft IoU | Mean hard IoU | Mean recall | Mean precision |
|---|---:|---:|---:|---:|---:|---:|
| destination_or_fixture | 280 / 280 | 0 | 0.329 | 0.364 | 0.955 | 0.367 |
| manipulated_object | 274 / 280 | 6 | 0.068 | 0.058 | 0.619 | 0.058 |
| mentioned_context_object | 0 / 112 | 112 | N/A | N/A | N/A | N/A |
| robot_arm | 336 / 336 | 0 | 0.353 | 0.343 | 0.663 | 0.441 |
| robot_gripper | 336 / 336 | 0 | 0.172 | 0.159 | 0.952 | 0.161 |
| task_fixture | 56 / 112 | 56 | 0.701 | 0.718 | 0.789 | 0.890 |

This table is computed across all 336 saved LIBERO held-out images. A channel counts as positive when its fractional target has nonzero valid occupancy; empty channels are counted but excluded from metric averages. The separate `object_correspondence.csv` covers only selected gallery frames.

The annotation pipeline merges `destination_objects` and `task_relevant_fixtures` in the `destination_or_fixture` query, and some context queries are repeated in task role construction. They cannot be separated into distinct destination-versus-fixture ground truth in this audit. The small manipulated-object result remains weak when the relevant pixels occupy few of 256 patches; see per-example rows and the role panels.

## Spatial specialization

Spatial maps and centroid summaries are computed over all 336 saved LIBERO holdout masks and all 256 BridgeData diagnostic masks, not just the displayed examples. They compare average soft activation, hard position frequency, utilization, hard-mask area, and centroid dispersion. A low centroid dispersion is evidence that a slot tends to occupy a stable image position; it does not establish why. The current measurements are:

- libero_heldout: mean slot centroid dispersion 1.68 grid cells; slot utilization spans 0.96–1.00.
- bridge_heldout: mean slot centroid dispersion 2.04 grid cells; slot utilization spans 0.99–1.00.

Inspect [spatial statistics](slot_spatial_statistics.csv), [aggregate maps](figures/spatial_specialization/), and [sampled within-demo temporal strips](figures/temporal_comparison/). The temporal samples are spaced observations from existing held-out demonstrations, not necessarily adjacent simulator frames. Slot indices are not tracked across time and may permute.

## Oracle FG/BG diagnostic

Each LIBERO example is evaluated with the existing exhaustive 256-subset search; the displayed subset maximizes background coverage subject to at least 98% fractional foreground recall. This is oracle-assisted and not deployable language inference. Reported metrics use fractional occupancy; the RGB overlays visualize binary patch classes at occupancy 0.5. Error colors: green correct background, blue correct foreground protection, red missed relevant foreground, yellow unnecessary foreground protection. BridgeData is omitted because it has no labels.

## Conclusions

1. **Object-centric grouping:** the assignment panels and spatial maps show whether slots follow objects or stable image regions. The role correspondence table shows only modest role-to-single-slot overlap overall; object-centric grouping is therefore not established by this run.
2. **Small manipulated objects:** performance is limited by 16×16 output granularity, and the previously measured manipulated-object best-soft-IoU of 0.0684 indicates that the model often does not isolate these role masks as a single slot.
3. **Destinations and fixtures:** available annotations combine some destination/fixture targets, so separate adequacy cannot be certified. Inspect the role/query panels rather than interpreting the merged channel as a clean instance label.
4. **Merging and splitting:** `role_best_overlap_mean`, `slots_iou_at_least_0_5`, per-image slot panels, and overlap CSVs provide evidence of poor single-slot matches; role/query unions are not instance masks, so merge/split counts are limited diagnostics.
5. **Fixed positions:** the aggregate slot maps and centroid dispersion test for spatial anchoring. These diagnostics are descriptive; no causal claim about positional learning is made.
6. **BridgeData versus LIBERO:** LIBERO has role/query masks; BridgeData is unlabeled. Consequently the datasets can only be compared visually and via mask-layout statistics, not segmentation accuracy.
7. **Stage 2:** this evidence does not yet justify treating slots as reliable object masks. Language alignment could still test whether text can select useful slots, but it should be framed as a diagnostic experiment and must not assume instance-quality discovery.

## Limits

- Coarse 16×16 mask grid; RGB interpolation is visualization only.
- LIBERO role/query unions can overlap, include robot components, or combine annotation keys; they are not clean object-instance IDs.
- BridgeData source uses a single converted camera and has no ground-truth segmentation.
- Oracle selection uses labels and is an unattainable upper bound for the learned model.
- Additional examples were stratified by an existing mask-quality proxy; they are illustrative, not an unbiased performance sample. Full split metrics remain in the Stage 1 report.
- Temporal strips use sparse saved observations and cannot establish tracking or temporal stability.
