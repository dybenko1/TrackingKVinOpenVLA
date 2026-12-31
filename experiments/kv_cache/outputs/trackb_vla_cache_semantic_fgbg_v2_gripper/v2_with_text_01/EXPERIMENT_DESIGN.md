# V2-WITH-TEXT-01 experiment design

## Question
Does fixed-interval reuse of prompt-text key/value projections in early decoder layers reduce complete OpenVLA policy-call latency while retaining approximately comparable V2 E3-Gripper task success?

## Frozen parent and treatments
The scientific parent is the V2 E3-Gripper implementation at KEEP-B-01 commit `e0e5a6bb608db14e7a028774563d2c8c33bf61c5`, with the V2 control path (`reuse_admission_fraction=0`). The experiment changes only the selected early decoder layers' text K/V projection behavior.

| Arm | Text K/V reuse layers (zero-based) | Text refresh |
|---|---:|---|
| V2-Control | none | every decision |
| V2-with-text-L5 | 0–4 | every five decisions |
| V2-with-text-L10 | 0–9 | every five decisions |
| V2-with-text-L20 | 0–19 | every five decisions |

The expected schedule within an uninterrupted episode is refresh at decisions 0, 5, 10, … and reuse between refreshes. A V2 cache invalidation or prompt-token change forces a full text refresh and restarts the five-decision interval from that decision. Reuse is episode-local and K and V use the same schedule.

## Held-constant V2 behavior
The E3 checkpoint, semantic threshold, gripper detector, query generation, V2 visual cache, task relevance selection, layer-adaptive visual schedule, 32-layer model, BF16 weights, action decode, processor, simulator, scenario, seeds, settling and official suite horizon are shared. No visual selection rule or production OpenVLA model code is changed. The experiment runner requests the eager/manual attention backend required by the experiment; all arms use it.

## Benchmark size and comparisons
The exact KEEP-B-01 / HTA-01 manifest contains 36 matched scenarios: 12 tasks across Spatial, Object, Goal and LIBERO-10, with three selected initial states per task. Four arms produce exactly 144 new closed-loop episodes. Each scenario is paired across all four arms. Scenarios are a regression benchmark, not a blind holdout.

Primary outcomes are complete synchronized policy-call latency and task success. Secondary outcomes include prefill/decode latency, paired wins/losses/ties, suite results, actual text K/V projection rows omitted, visual rows processed, text-source age, and layer-wise K/V stability. Omitted projection rows and estimated compute are not interpreted as speedup.

## Prespecified isolated diagnostics
At matched observations, compare the cached text K/V source with a fresh text K/V counterfactual using the same prompt, model, incoming cache state, and model weights. Keep reference work outside production timing. Report K and V errors separately by layer and source age 0–4, plus action-token disagreement and continuous action deviation. Compare scene feature drift, semantic FG/BG changes, task relevance, and visual schedule as diagnostics. No result changes the fixed schedule.

## Statistical approach
For each treatment, compare against the contemporaneous V2-Control on identical scenario identities. Report absolute success differences, paired wins/losses/ties, suite-stratified summaries, and scenario-cluster bootstrap confidence intervals. A nonsignificant test is not evidence of equivalence or noninferiority. Latency comparisons use paired scenario summaries and report median and P95 as well as means.

## Scope limits
No training, checkpoint changes, new visual selection, adaptive text schedule, K/V asymmetry, hidden-state recycling, quantization, KEEP-C, HTA, FlashAttention 2, or extra episodes. A treatment is not accepted as a latency improvement unless synchronized end-to-end policy timing improves with behavior reported alongside it.
