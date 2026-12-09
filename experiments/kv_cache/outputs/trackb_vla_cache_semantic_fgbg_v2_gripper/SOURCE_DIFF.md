# V1-E3 to V2-E3-Gripper source change

**Base:** `7897c131ebbbc111066f15b9c27352a8f94f4a9c` (V1-E3)

V2 changes one scientific mechanism: after capturing native normalized OpenVLA DINO block-24 patches during the existing visual pass, it runs the frozen S1 gripper keypoint head, maps its predicted center to a clipped 3×3 region on the native 16×16 patch grid, and removes those patches from the semantic background candidates before the unchanged upstream task-relevance selection. Invalid confidence requests a full refresh. No weights were trained or modified; no second DINO forward was added.

Implementation, validation, matched-input timing, restartable execution, aggregation and tests are in `experiments/kv_cache/experiments/vla_cache_semantic_fgbg/`. The exact line-level V1-to-V2 changes are the Git diff from the base commit to this experiment commit:

```sh
git diff 7897c131ebbbc111066f15b9c27352a8f94f4a9c..HEAD -- experiments/kv_cache/experiments/vla_cache_semantic_fgbg/
```

The runnable upstream overlay remains pinned to VLA-Cache `a4909880573868dee2769343d52e793c0341678b`; actual patched runner/model source SHA-256 values are in `runtime_manifest.json`.
