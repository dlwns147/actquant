# E-0089 — Q-019 stage 2 (dense): baseline table for long reasoning at equal memory, Qwen3-8B (measurement)
kind: measurement (no win / kill predictions; it is the table a stage-3 method must beat). Where: gs15 GPUs 1, 2, 4, 5,
6, 7 (idle); <= 30 GPU-h.

## Why
E-0085 (dense 8B, 100 MATH level 4-5, think 16K): fp16 84, W4+KV4 84, W4+KV3 84, W4+KV2 85, but the knapsack pick at
5.155 GiB 74 and the grid pick at 5.155 GiB 67 (cap 17% / 22%). Those picks were not matched in memory to the uniform
arms (W4+KV4 = 6.38 GiB by the project formula), so it is not yet known whether the searches lose because they search
badly for long reasoning or because their budget is smaller. Stage 2 fixes the budget and compares allocation rules.

## Budgets (project memory formula as E-0062 / E-0085, same context length)
B_hi = memory of W4+KV2 (the cheapest uniform arm at fp16 accuracy in E-0085); B_mid = 5.155 GiB (E-0085's picks);
B_lo = B_mid - (B_hi - B_mid) (below every uniform W4 arm). The executor reports the three numbers before launch.

## Arms (per budget; each pick at or under the budget, slack reported)
1. Uniform: the best uniform W/KV config fitting the budget (W4+KV2 at B_hi; at B_mid / B_lo the uniform config
   closest under budget from the project space, e.g. W3+KV2 or W4+KV2 with KV pruning, named in the report).
2. Knapsack: the project's knapsack search (E-0022 / E-0062 space and objective) at the budget.
3. Grid: the project's grid search at the budget.
4. Related work, layer-wise KV (KVTuner-style): W fixed at uniform W4 (or W3 at B_lo if W4 does not fit), per-layer K/V
   bits chosen by the published sensitivity rule to fill the budget.
5. Weight-first rule: lowest-sensitivity weight layers to W3/W2 first, KV fixed at KV2 (the reverse priority of arm 4).
Shared at B_hi only (already measured): fp16 reference, re-run on the new items.
Weights: the project's dense AWQ table (clipped; E-0085 shows clipped W4+KV4 = fp16). KIVI KV as E-0085.

## Items and endpoint
200 MATH test problems, levels 3-5, not in MATH-500, not in E-0078 / E-0085 / E-0087 (seed 89089); thinking, Qwen3
sampler, 16K cap, per-item seeds shared by arms. Development items (a stage-3 verdict uses MATH-500).

## Report
Per budget x arm: chosen config (W bits per layer, KV bits per layer, pruning), memory and slack, accuracy, cap rate,
tokens mean / median, failure types, accuracy among runs finished in every arm at that budget (post-treatment),
per level / subject. Paired differences vs fp16 and vs the uniform arm at the same budget, bootstrap 95% CI and sign
test. For each search pick: which layers / components got fewer bits than uniform, and whether cap failures (unfinished
thinking) or wrong answers carry the loss. Seconds per item.

## Use
The table stage 3 must beat: at each budget the best arm is the reference. If knapsack / grid lose to uniform or to
arm 4 at equal memory by >= 5 points (paired CI excluding 0), their objective is misfit for long reasoning: stage 3
targets the objective (a long-generation-aware score), not the search. If they tie the best arm at every budget,
stage 3 targets the budgets below B_lo.
