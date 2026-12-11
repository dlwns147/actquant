# Audit E-0097

**KILL under the locked LOSS rule.** Long-trace dNLL and short-context KL each scored 287/400. The paired difference was **0.00 percentage points, 95% interval [−3.75, +3.75]**. Its upper bound clears the registered kill threshold of +5 by 1.25 points. This excludes the specified improvement for these two allocations at Tc. Smaller gains, and a gain of five points on Level 5 alone, remain compatible with the data.

## Recomputed verdict

I paired the retained accuracy rows by MATH item. For each contrast, I recomputed the empirical paired-bootstrap distribution from the counts of item differences of −1, 0 and +1. This gives the percentile limits without Monte Carlo sampling. I separately inspected the registered 10,000-draw intervals in the full experiment’s `verdict_record.json`.

| Long-trace allocation minus | Long only / comparator only | Difference, points | Recomputed decision interval | Recorded decision interval | Gate |
|---|---:|---:|---:|---:|---|
| Short-KL knapsack | 30 / 30 | 0.00 | [−3.75, +3.75] | [−3.75, +3.75] | LOSS passes. REPLACE fails both the +5 point estimate and positive lower bound. |
| Uniform KV2 | 52 / 29 | +5.75 | [+0.50, +11.00] | [+0.50, +11.00] | Non-inferiority passes. |
| Short-KL grid | 31 / 33 | −0.50 | [−5.25, +4.25] | [−5.50, +4.25] | Non-inferiority fails. |
| Progressive KV4→KV2 | 36 / 30 | +1.50 | [−3.25, +6.25] | [−3.50, +6.25] | Non-inferiority fails. |

The primary interval is 95%. The three rival intervals use the registered Bonferroni correction and a strict lower-bound threshold of −3 points. The largest difference between recomputed and recorded endpoints is one item, 0.25 points. Every gate agrees. The generic `score.py` predictions taken literally give **hold** because the point estimate satisfies neither `above +0.05` nor `below 0`. The locked prose explicitly defines LOSS using the **upper confidence bound**, which the custom finalizer implements correctly.

## Per level and outputs

All entries are differences in accuracy points, computed on the same items within each row. The primary column includes its recomputed 95% interval. FP length gives every arm a common item classification. The last two rows condition on the short-KL arm’s outcome and describe transitions.

| Tc subset | n | Long − short KL [95%] | Long − uniform | Long − grid | Long − progressive |
|---|---:|---:|---:|---:|---:|
| Level 3 | 148 | −2.03 [−8.11, +4.05] | +6.08 | +1.35 | +1.35 |
| Level 4 | 107 | −3.74 [−11.21, +3.74] | −0.93 | +0.93 | +0.93 |
| Level 5 | 145 | +4.83 [−1.38, +11.03] | +10.34 | −3.45 | +2.07 |
| Original 200 | 200 | −0.50 [−5.50, +4.50] | +9.00 | +1.50 | +5.50 |
| New 200 | 200 | +0.50 [−5.00, +6.00] | +2.50 | −2.50 | −2.50 |
| FP <4K | 76 | −3.95 [−10.53, +2.63] | +2.63 | −1.32 | +1.32 |
| FP 4–8K | 106 | +0.94 [−4.72, +7.55] | +0.94 | −2.83 | +0.94 |
| FP 8–16K | 101 | −2.97 [−10.89, +4.95] | +5.94 | 0.00 | −1.98 |
| FP 16–32K | 82 | +2.44 [−8.54, +13.41] | +9.76 | −2.44 | +2.44 |
| FP capped | 35 | +8.57 [−2.86, +20.00] | +17.14 | +11.43 | +11.43 |
| Short KL finished | 309 | −9.39 [−12.94, −6.15] | +4.21 | +0.32 | +0.65 |
| Short KL capped | 91 | +31.87 [+21.98, +41.76] | +10.99 | −3.30 | +4.40 |

**Termination gains and losses nearly cancel.** Long recovered 29 correct answers where short KL capped, and capped on 28 items short KL answered correctly. Overall, long capped 92 times and short KL 91 times. Their finished-answer scores were 287/308 and 287/309. Long had 86 open-thinking caps and six after thinking closed, versus 84 and seven for short KL. Mean generation lengths were 16,761 and 16,810 tokens.

Two paired outputs show both directions. On `math|284`, short KL reached 32,768 tokens mid-expression with a median margin of 13.0. Long returned the gold boxed `7` in 14,785 tokens at a median margin of 5.5. On `math|1375`, short KL returned the gold boxed `48` in 30,210 tokens. Long was still reconsidering the seating arrangement at the cap. Both had median margin 3.25 on that item. Across all items, the long and short arms’ reported median-margin summaries were 6.43 and 6.34, mean entropies 0.382 and 0.380, and mean log-probabilities −0.311 and −0.310. These signals accompany essentially the same overall completion rate.

**The production scorer misses mathematical equivalences.** On `math|2573`, both arms returned the gold factors in reverse order and received zero. On `math|2313`, both returned `x ≥ 3` for gold `[3,∞)` and received zero. Correcting just those two examples would raise both arms from 287 to 289, with the same paired difference. The registered score is reproducible. A complete mathematical regrading was outside the retained scoring check.

## Validity

- **PASS — coverage and aggregates.** All six arms have the same 400 evaluation items, 200 per cohort. Correct totals in FP, uniform, short KL, grid, long and progressive order are 341, 264, 287, 289, 287 and 281. These agree with `metrics.json` and `tables.md`. No separate results figure was present.
- **PASS — production scoring path.** `finalize97.py` calls E-0087 `finalize87.score`, which delegates MATH to `mathscore.score_ids`. It enforces the 32,768-token cap. All capped outputs scored zero. The equivalence failures above limit the interpretation of absolute accuracy.
- **PASS — fit/evaluation separation.** I compared the 48 calibration prompts with both 200-item evaluation sets after case and whitespace normalization and found no shared prompt. The calibration sampler uses MATH train. Short KL uses 32 WikiText-2 windows of 2,048 tokens.
- **PASS — matched primary baseline and registered rivals.** Both primary arms use the same W4 weights, FP32 recurrent state, sampler, cap and modeled peak of 7.8654 GiB, below the permitted 7.8770 GiB. They allocate the same number of width increments across different attention components. Grid uses paired-layer groups. Uniform uses KV2. Progressive switches from KV4 to KV2 after 1,408 generated tokens. The BF16 anchor changes weight precision as well as KV precision, so its 13.5-point lead over long cannot be assigned to KV alone.
- **PASS — tier and arm logic.** The original-cohort FP–uniform gap was 22.5 points, exceeding the five-point eligibility threshold for Tc. Long dNLL averages within each full trace and weights the 48 traces equally. Removing the implementation’s zero clamp leaves the selected long allocation unchanged. The registered short-trace arm was omitted as planned.
- **PASS — sanity and smoke continuity.** The recorded checks show all-four-width token agreement on 4/4 items, zero stored-code mismatches, mixed-width B1/B16 agreement on 8/8 items, and maximum scorer discrepancy of 0.00193 against the 0.002 tolerance. All four allocation-arm smoke and production launches record revision `d8fbb7a8333295af`. Smoke, full-run and locally hashed finalizers share SHA-256 `09232773f524cf7690860126cf3368c7dc1deaddfcd949e7441d85fea2667313`.
- **FAIL — complete job-exit reconciliation.** The split `Tc-2-e90` and `Tc-3-e90` launches lack individual end records. The retained long, progressive and both new-cohort allocation logs have START stamps without matching EXIT stamps, although end records exist for those runs. The paired full-run rows are present.
- **PASS — preregistration lock.** The file SHA-256 is `bbbd29e5016964f524eb1416acbae98d34cb4a219f6ccb8f107f3b3f30e2b316`, matching `prereg.lock`.
- **PASS — published citations.** I verified the named method papers. The preregistered published-reference-number list is empty and no E-0097 `related.md` was supplied. The 71.75% short-KL result is a local sensitivity-knapsack configuration. The 70.25% progressive result is a local single-switch configuration. Neither supplies a same-model, same-task published difference or a reproduction interval. Superiority over the published methods remains open. [KVTuner](https://proceedings.mlr.press/v267/li25dd.html) · [PM-KVQ](https://arxiv.org/abs/2505.18610) · [Quamba2](https://arxiv.org/abs/2503.22879) · [QuaRot](https://arxiv.org/abs/2404.00456) · [KIVI](https://proceedings.mlr.press/v235/liu24bz.html) · [AWQ](https://arxiv.org/abs/2306.00978)

**What I could not verify.** The referenced smoke manifest was absent. The retained output excerpts and signal summaries support the item checks above, but the remote per-token files were unavailable for an independent decode-and-rescore. The memory comparison is at the registered B16 **measured-function** tier. Accuracy generation used B192 for the four allocation arms, and the progressive memory calculation includes a 36 MiB estimate for padding scratch. I could verify the modeled fit, but not an observed final B16 deployment peak for every selected configuration.

```audit
pass: true
verdict: kill
interval: "Long minus short KL: 0.00 points, paired 95% [−3.75, +3.75], n=400. LOSS threshold: upper bound < +5."
full_run_verified: true
scope: "On the pooled 400 MATH level 3–5 items, Qwen3.5-4B thinking at cap 32,768, W4 weights, FP32 recurrent state and modeled Tc memory, the selected long-dNLL allocation fails to improve registered accuracy by five points over the selected short-KL allocation."
published: []
blocking: []
nonblocking:
  - class: V
    flip: "kill -> kill"
    bound: "Long minus grid has a recorded simultaneous interval of [−5.50, +4.25] points. Level 5 long minus short KL is +4.83 [−1.38, +11.03]."
    finding: "The primary LOSS does not establish that average KV width alone determines accuracy or that layer allocation is immaterial."
    fix: "Record the excluded five-point pooled gain for the two tested allocations. Leave the width-only mechanism and subgroup gains open."
  - class: V
    flip: "kill -> kill"
    bound: "Two explicit equivalent-answer false negatives per primary arm change 287/400 to 289/400 in both arms when corrected alone."
    finding: "The registered grader undercounts mathematically correct finished answers."
    fix: "Label the endpoint production-scorer accuracy. Use equivalence adjudication of finished wrong-answer rows before reporting mathematical correctness."
```