# P0 Numerical Parity Audit

## Scope

108 saved policy observations were selected: six evenly spaced frames from each of nine scenarios for original E3 and E3-RP source trajectories. For every observation, F (Fresh) generated a cache; D and S received independent clones of that same observation's cache, RGB, prompt, visual selection mask, and prefill. No environment steps were run. This isolates projection numerics; it does not measure stale-cache temporal error.

## Results

- Dense substitution D matched Fresh prefill logits exactly: **108/108**.
- Reused K/V source rows remained bitwise equal in D/S: **108/108**.
- Selective S generated the same complete six-token action sequence as D in **100/108 (92.6%)**.
- D/S first-action full-vocabulary JS: mean **0.0011878**, P95 **0.00708357**, max **0.00963069** nats.
- Prefill logit MAE: mean **0.0757291**; max absolute difference mean **0.5013**, maximum **1.062**.
- Decoded continuous action maximum absolute difference: mean **0.00486056**, maximum **0.247206**.

| Model branch | Samples | Exact six action tokens | Mean first-token JS | Max prefill logit abs error | Max decoded action abs error |
|---|---:|---:|---:|---:|---:|
| original E3 | 54 | 50/54 | 0.00119846 | 1.062 | 0.09777 |
| E3-RP | 54 | 50/54 | 0.00117715 | 0.875 | 0.2472 |

## Local projection diagnosis

At the actual masks, native BF16 full-project-then-gather versus gathered-row projection produced mean per-row-group maximum absolute error **0.07573** at the end-to-end logit level; across local K/V projection rows the average maximum element error was **0.0516312**, P95 **0.125**, maximum **0.25**. The same captured hidden states and represented weights in FP32 reduced local maximum error to mean **7.46572e-06** (maximum **4.3869e-05**). This strongly supports a BF16 row-shape/kernel numerical effect for the isolated projection, while not ruling out other backend-dependent effects. It does not establish that FP32 selective execution is a practical mitigation; its latency/cost has not yet been measured.

The deterministic projection profiles cover 16, 32, 64, 128, 192 and 256 selected visual rows, with the actual mask and all nonvisual positions retained. Post-RoPE K is recorded separately. See [`precision_and_kernel_ablation.csv`](precision_and_kernel_ablation.csv) and [`local_projection_error.csv`](local_projection_error.csv).

## Decision and limitations

The result is **not exact action parity**: 8 of 108 complete action-token sequences differ. Mean first-action JS is small, but maxima and decoded action changes are nonzero. Thus the BF16 row-shape effect is real and behaviorally relevant on a minority of sampled observations. P2 may proceed only with this numerical confound disclosed and with a dense reference on matched observations; selective-vs-dense behavioral attribution must remain qualified.

This audit captures per-layer fresh K/V errors, but not per-layer hidden-state or attention-output tensors. JS is measured for the first action distribution; action decoding is compared autoregressively. Full teacher-forced distributions for every token and component timing are not included here. Historical role labels are excluded because the earlier spatial alignment defect is unresolved. No weights, policy code, or training artifacts were modified.
