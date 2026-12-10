# E-0089 — Q-019 stage 2 (dense): baseline table for long reasoning at equal memory, Qwen3-8B (measurement)
kind: measurement (no win / kill predictions; it is the table a stage-3 method must beat). Where: gs15 GPUs 1, 2, 4, 5,
6, 7 (idle); <= 30 GPU-h.

## Why
E-0085 (dense 8B, 100 MATH level 4-5, think 16K): fp16 84, W4+KV4 84, W4+KV3 84, W4+KV2 85, but the knapsack pick at
5.155 GiB 74 and the grid pick at 5.155 GiB 67 (cap 17% / 22%). Those picks were not matched in memory to the uniform
arms (W4+KV4 = 6.38 GiB by the project formula), so it is not yet known whether the searches lose because they search
badly for long reasoning or because their budget is smaller. Stage 2 fixes the budget and compares allocation rules.

## Memory accounting (Review 1 issue 1)
Payload-controlled table: memory = the project formula (E-0062 / E-0085: weights incl. scales, KV incl. scales and the
FP residual window) at batch 1, 16K generated + prompt tokens, fake-quant evaluation. It is not a measured peak; the
equal-measured-peak reference for stage 3 stays open until packed kernels exist for every pick (E-0080 did it for
hybrid only). Said in every table.

## Tiers (Review 1 issue 2)
Before any phase-B launch the executor enumerates the feasible space at each candidate tier from the actual cost table
(uniform candidates, minimum fixed-weight KV cost, attainable layer swaps, each arm's pick and slack) and reports it.
T_hi = formula memory of uniform W4+KV4; T_mid = of uniform W4+KV3; T_lo = 5.155 GiB (E-0085's picks). At T_hi and
T_mid both a weight-down / KV-up and a KV-down / weight-up trade exist. A cell where an arm has no feasible or no
distinct pick is marked "infeasible" or "same as arm k" (one run reused), never substituted.

## Arms (per tier; at or under the tier, slack reported; pruning only where the arm's own space has it)
1. Uniform: W4+KV4 at T_hi, W4+KV3 at T_mid; at T_lo the uniform config with the highest formula memory under the tier
   from {W4, W3} x {KV4, KV3, KV2}, no pruning (rule fixed here, not chosen after results).
2. Knapsack: the project's knapsack search (E-0022 / E-0062 space and objective, pruning included) at the tier.
3. Grid: the project's grid search, same space and objective.
4. Layer-wise KV sensitivity (a KVTuner-style proxy, named so; not a reproduction of KVTuner): weights uniform W4 (W3
   where W4 cannot fit), per-layer K / V bits in {2, 3, 4} by a sensitivity ranking from the E-0062 calibration set.
5. Weight-first: KV uniform (KV4 at T_hi, KV3 at T_mid, KV2 at T_lo), weight layers lowered W4 -> W3 in order of the
   calibration sensitivity until the tier is met (literal zero-downgrade rule). At T_hi and T_mid this is the uniform
   arm (reused, counted once); it is a distinct arm only at T_lo. No trade is claimed where picks coincide.
6. Progressive KV (E-0078's schedule, PM-KVQ-like; a Qwen3 transfer, no reproduction claim): W4; KV4 for the first s
   generated tokens, then the cache re-quantized to KV2. Prompt reservation p = the longest prompt among the 200 items,
   rounded up to the KV group; L = 16,384. Formula peak = W4 + max(KV4(p+s), KV2(p+L)); s = the latest switch (a
   multiple of the KV group) with that peak <= tier; slack reported. If s >= L the arm equals static W4+KV4 (reused);
   if even s = 0 exceeds the tier the cell is "infeasible".
References: fp16 and uniform W4+KV2 on all 200 items (phase A). W4+KV2 is also a member of the comparison family,
diagnosis and hurdle at every tier it fits (its outputs reused, identical picks counted once).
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

## Diagnosis per search (Review 1 issue 3)
For knapsack and grid separately, at each tier: is the best arm's config representable in the search space and
feasible? Its score under the frozen search objective vs the pick's score. Classes: ranking reversal (objective
prefers the pick, accuracy prefers the other) -> objective; excluded (not representable) -> space; missed (objective
prefers the other but search did not find it) -> optimizer.

## Use (Review 1 issue 5)
Comparisons per tier: each search (2, 3) vs every other arm at that tier; paired accuracy difference with a bootstrap
interval, Bonferroni over the comparisons at that tier (family error .05 per tier). Capped runs score 0; runs lost to
infrastructure are re-run, else reported as unresolved pairs with both possible outcomes.
- A search "loses" at a tier to each arm that beats it by >= 5 points with the interval excluding 0. Each such
  comparison is diagnosed with that comparator's own feasibility, representability and frozen-objective score; several
  supported diagnoses are all kept. Equal objective scores are recorded as a tie and the frozen tie-break is checked
  before an optimizer miss is named. Reported per search and tier; mixed outcomes stay separate.
- A search "holds" at a tier only if every comparison's lower bound for (search - other) is > -.05.
- If both searches hold at every tier, stage 3 targets tiers below T_lo. Otherwise unresolved cells are reported as
  such. The stage-3 hurdle is the best arm per tier among the project rules and arm 6 (named as a transfer).
Review 1: issue 1 accepted (payload-controlled, said so); 2 accepted (tiers with trades, enumeration first); 3 accepted
(diagnosis); 4 accepted in part (arm 4 renamed as a proxy; arm 6 progressive added as the long-CoT comparator transfer,
no reproduction of PM-KVQ's calibration); 5 accepted (per search / tier rules, Bonferroni, capped = 0).
Review 2: issues 1-4 accepted (W4+KV2 in every family it fits; per-comparison diagnosis with ties; arm 5 literal rule,
distinct only at T_lo; arm 6 prompt reservation, latest admissible switch, reuse / infeasible rules).
- Reviewed: review_3, sha256 08d6ea497c03823e9e654f7a1be5f6e525ccd898d9a689cf03ca0708ab312e27
