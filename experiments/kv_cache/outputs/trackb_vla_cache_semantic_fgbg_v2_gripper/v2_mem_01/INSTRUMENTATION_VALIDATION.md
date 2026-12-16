# Instrumentation validation

Live Jetson/container validation was run on LIBERO Spatial task 4, state 0, using the frozen V2-E3-Gripper checkpoint. Two successive policy decisions were compared against uninstrumented V2 from independently deep-copied incoming cache states (decision 0 full prefill; decision 1 selective reuse). Full machine-readable details are in `INSTRUMENTATION_VALIDATION.json`.

Both decisions passed exact checks for policy action, semantic/gripper/task-relevance selector state including reuse positions and layer schedule, outgoing K/V and attention state hashes, and observed absolute-position row counts versus the decoder/K/V projection monitor. Native DINO capture was `[256,1024]` at both steps; the observer's own layer hidden-row totals matched V2. The selective step had 292/225/179 rows at the adaptive pruning stages, with 189 visual patches through layers 2–5 and 143 through layers 6–31; remaining key context stayed full. The hook only observes layer inputs and existing DINO output, and does not change module outputs.

An earlier bounded attempt first imported the main checkout instead of the verified V2 import order (`ModuleNotFoundError: tensorflow_graphics`), then exposed a faulty test assertion that incorrectly expected uniform rows across an adaptive schedule. Both were corrected; the passing run used the V2 pinned import precedence and validates variable per-layer row counts against actual hidden and K/V projection rows.

No V2 selection, cache lifecycle, model weights, or architecture were modified. Full 9-scenario replay is running detached after this gate.
