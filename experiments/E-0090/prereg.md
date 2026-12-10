# E-0090 — Q-019 stage 2 (hybrid): KV allocation table for long reasoning at equal KV memory, Qwen3.5-4B (measurement)
kind: measurement (no win / kill predictions; the table a stage-3 method must beat). Where: gs15 GPUs 0, 3, 7 then any
freed lane; <= 45 GPU-h (E-0087: 66-75 GPU-s per item -> ~3.9 GPU-h per arm of 200).

## Why
E-0087 (stage 1; no benchmark labelled USE). Hybrid 4B, cap 32K: MATH FP 87.5, KV2 55.0 (gap +32.5 [+17.5,+47.5]),
FP cap rate 12% at 32K (COSTLY: 7.2 GPU-h per arm for +-5); GPQA and AIME CAPPED (FP cap 40% / 57%). By E-0087's Use
rule the hybrid benchmark is MATH at a 32K cap (lowest FP cap rate), with finish rate and accuracy-given-finish
reported separately. E-0084 (GSM8K dev, 16K): KV4 .803, KV3 .840, KV2+KV4 on 2 layers .763, KV2 .690. On the hybrid
the allocation lever is KV bits per full-attention layer (E-0076: W4 only; state codec fixed).

## Fixed
Weights W4 AWQ-only (Q-020; E-0086: = GPTQ = BF16 on long thinking). State PACE48 (E-0068 a-series). KIVI KV (group,
residual window as E-0084). Thinking, Qwen3.5 recommended sampler, per-item seeds shared by arms, cap 32,768.
Items: 200 MATH test problems levels 3-5, not in MATH-500 and not in E-0078 / E-0085 / E-0087 / E-0089 (seed 90090).
Memory: KV payload per token by E-0084's formula (scales and FP window included) at the 32K cap, batch 1; state and
weights are equal across arms. Payload-controlled, not a measured peak (said in every table).

## Arms
Phase A (cannot change): FP reference (BF16 weights and KV, FP32 state); W4 + uniform KV4; W4 + uniform KV3;
W4 + uniform KV2.
Phase B (tiers T_3 = uniform KV3 payload, T_2.5 = midpoint of KV2 and KV3 payloads; each pick at or under its tier,
slack reported; a pick equal to another arm is reused and counted once; no feasible distinct pick -> "infeasible"):
1. Layer-wise KV sensitivity (KVTuner-style proxy, named so): per full-attention layer K / V bits in {2, 3, 4} ranked by
   a calibration sensitivity (E-0062-style short calibration), filled greedily to the tier.
2. E-0084's mixed map unchanged (KV4 on layers 27 and 31, KV2 on the other six full-attention layers; mean 2.5 b):
   entered at T_2.5 only (it is that tier's payload up to slack); no extension rule at T_3.
3. Progressive KV (E-0078 schedule, PM-KVQ-like transfer, no reproduction claim): KV4 for the first s generated tokens,
   then re-quantized to KV2; prompt reservation p = longest prompt of the 200 items; payload peak
   max(KV4(p+s), KV2(p+L)); s = latest admissible switch (multiple of the KV group); s >= L -> equals KV4 (reused);
   s = 0 infeasible -> "infeasible".
4. Knapsack over per-layer KV bits with the project's short-context objective (E-0062 JSD on calibration text) at the
   tier: the Transformer-side baseline applied to the hybrid's full-attention layers.

## Report
Per arm: config (bits per layer), payload and slack, accuracy, finish rate (closed thinking and answered), accuracy
given finish (post-treatment, labelled), cap rate at 16K and 32K, tokens mean / median, failure types, per level.
Paired differences vs FP and vs uniform KV3 / KV2, bootstrap 95% CI, sign test. Seconds per item.

## Use
Per tier, each phase-B arm vs every arm at or under that tier (uniform KV3 at T_3, uniform KV2 at T_2.5 and T_3);
Bonferroni over comparisons per tier (family .05). An arm "beats" another by >= 5 points with the interval excluding 0;
"holds" if every lower bound of (arm - other) > -.05. The best arm per tier is the stage-3 hurdle. If knapsack (arm 4)
loses to any arm at a tier, its frozen-objective score of the winner is logged (ranking reversal -> objective is the
stage-3 target). Capped runs score 0; infrastructure losses re-run, else unresolved pairs with both outcomes.

## Revision after review 1
- Cost (issue 1): before any phase-B evaluation the executor materializes every pick (K / V map per layer, payload,
  slack) at both tiers, removes duplicates, and costs the distinct set at the measured GPU-s per item. The union of all
  distinct eligible configurations (phase A + phase B, both tiers) is costed once, calibration included. If it exceeds
  45 GPU-h, every pick is kept and a common paired item count n < 200 (the first n of the frozen item order) is fixed
  from the cost table for the phase-B arms before any phase-B accuracy is seen; phase-A arms are compared on those n.
- Diagnosis (issue 3): as E-0089 — every supported loss of arm 4 is diagnosed with that comparator's representability
  (a progressive schedule is not representable in a static map: "space"), feasibility, and both frozen-objective scores
  (strict reversal -> objective; better-scoring missed -> optimizer; ties by the frozen tie-break); mixed diagnoses kept.
- Action (issue 4): this table selects a PROJECT baseline (hurdle) for the stage-3 contest; arms 1 and 3 are named
  transfers of KVTuner / PM-KVQ ideas, not reproductions; no published-method performance is claimed. Stage-3 adoption
  needs a common measured peak (packed, E-0080 path) including conversion workspace, recorded separately for arm 3.
  The progressive path must re-quantize the retained prefix K / V and write new tokens at KV2 (checked in smoke).
- Hurdle (issue 5): the hurdle at a tier = the set of arms (all distinct eligible arms at or under it) without a
  supported loss there (a loss = some arm ahead by >= 5 points inclusive with the Bonferroni interval excluding 0). The
  empirical leader is reported descriptively (ties: lower payload, then arm order), with no superiority claim. A call
  is decisive only when every admissible completion of unresolved pairs gives it.
- Scope (issue 6): conditional on W4 AWQ-only and PACE48. Joint W / KV allocation on the hybrid stays open except as
  E-0076 bounds it (W3 under every quantizer loses .1-.6 on long thinking and saves 0.4 GiB of 24 at 128K x 16; W2
  collapses), so no weight trade is in this table's menu.
Review 1: issues 1-6 accepted as above (issue 2: original map, T_2.5 only).
- Review 2 issue 2: accepted — at each tier the comparison family is ALL unordered pairs of distinct eligible
  configurations at or under it (phase A included, after deduplication); the same family sets the Bonferroni divisor
  and hurdle membership. Review 2 issue 1: accepted — union costed once, common n instead of dropping a tier.
- Reviewed: review_3, sha256 589725faaaf2f82d2af09a227537d4ef1ccea664eb185e466db94d39020349ef
