# E3 Expanded objective (frozen before extraction)

For image `i`, independent text query `q` and patch `p`, let
`z[i,q,p] = alpha * cosine(normalize(MLP(CLIP(q))), normalize(student_patch))`,
with `alpha=10`. Task-union logits use a hard maximum over valid independent
queries at each patch. The inference score convention remains the original
Talk2DINO `sigmoid(cosine)` and original CLEAN mechanism (`lambda_bg=0.2`);
the training scale does not change inference thresholds.

## Masked positive-weighted BCE

For fractional occupancy `y in [0,1]`, validity weight `m in [0,1]`, and
`w(y)=1+(4-1)y`, each image/query BCE is
`sum_p(m*w(y)*BCEWithLogits(z,y)) / max(sum_p(m*w(y)), 1)`.
Invalid or ambiguous pixels have `m=0`, so they enter neither numerator nor
denominator and are never relabelled as background. A confirmed empty query is
excluded from category loss; it is not an all-background positive example.
Task-union background pixels remain supervised only where `m>0`.

## Soft Dice and reductions

For a non-empty valid target, `DiceLoss=1-(2*sum(m*sigmoid(z)*y)+1)/
(sum(m*sigmoid(z))+sum(m*y)+1)`. If `sum(m*y)==0`, Dice loss for that
image/query is defined as zero; its valid BCE contribution is retained where
the query is otherwise supervised. Category losses are first averaged within
each semantic role represented in an image, then averaged over represented
roles, then over images. This role-balanced reduction prevents numerous robot
or manipulated-object prompts from dominating destination, fixture or gripper
queries. The task loss is reduced per image with the same masked BCE/Dice
definitions after hard-max query aggregation.

## Feature preservation and total loss

`L_preserve = mean_(i,p) [1-cosine(student_patch[i,p], stopgrad(teacher[i,p]))]`.
It has no path into the projection MLP and acts only on block 24. The frozen
teacher is the original OpenVLA block 24 plus final LayerNorm.

`L = 0.35*L_category + 0.45*L_task + 0.20*L_preserve`.

Before the full run, record disposable per-loss/per-parameter-group gradient
norms. The disposable update uses cloned trainable components and a saved RNG
state; it cannot mutate the epoch-zero model, optimizer, scheduler or seed
state used by the experiment.
