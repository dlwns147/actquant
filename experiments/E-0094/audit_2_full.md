# Independent audit of E-0094

## Recomputed verdict

**Hold C-0161.** Neither locked decision tier qualifies for REPLACE or LOSS. The added T24c tier leaves the decision unchanged. At T1, 34 items favor the new objective and 19 favor the old one. That gives exactly +5 points, but the simultaneous lower bound is negative. At T24a the upper bound exceeds the +2-point LOSS cutoff. At T24c the +4-point gain misses the replacement threshold, its lower bound touches zero, and the grid lower bound touches the strict −2-point noninferiority cutoff.

All entries below are percentage-point differences in production-scored accuracy. I paired by item ID and recomputed percentile intervals from the exact empirical paired-bootstrap distribution. For n pairs this is the sum of n independent draws from the observed frequencies of −1, 0 and +1. A and A2 use separate within-tier Bonferroni families. B uses an ordinary paired 95% interval. I inspected the executor’s seeded 10,000-resample intervals separately. For example, its T1 primary upper endpoint is +11.0 versus +10.7 here. The decisions agree.

| Tier | Rival to full trace | Full-only / rival-only correct | A | A2 | B |
|---|---|---:|---|---|---|
| T1 | uniform | 231 / 0 | 77.0 [71.0, 82.7] | 77.0 [70.7, 83.0] | — |
| T1 | knap | 34 / 19 | 5.0 [-0.7, 10.7] | 5.0 [-1.0, 11.0] | — |
| T1 | grid | 37 / 16 | 7.0 [1.3, 12.7] | 7.0 [1.0, 13.0] | — |
| T1 | knap_short | 33 / 18 | — | 5.0 [-1.0, 11.0] | 5.0 [0.3, 9.7] |
| T24a | uniform | 7 / 9 | -0.7 [-4.0, 2.7] | -0.7 [-4.0, 2.7] | — |
| T24a | knap | 7 / 9 | -0.7 [-4.0, 2.7] | -0.7 [-4.0, 2.7] | — |
| T24a | grid | 9 / 7 | 0.7 [-2.7, 4.0] | 0.7 [-2.7, 4.0] | — |
| T24a | knap_short | 7 / 9 | — | -0.7 [-4.0, 2.7] | -0.7 [-3.3, 2.0] |
| T24a | prog | 5 / 9 | -1.3 [-4.7, 1.7] | -1.3 [-4.7, 1.7] | — |
| T24c | uniform | 264 / 0 | 88.0 [83.3, 92.3] | 88.0 [83.0, 92.3] | — |
| T24c | knap | 19 / 7 | 4.0 [0.0, 8.0] | 4.0 [0.0, 8.3] | — |
| T24c | grid | 14 / 9 | 1.7 [-2.0, 5.7] | 1.7 [-2.3, 5.7] | — |
| T24c | knap_short | 13 / 8 | — | 1.7 [-2.0, 5.7] | 1.7 [-1.3, 4.7] |

The two T24a machine rows share a contrast, −0.67 points with ordinary 95% interval [−3.3, +2.0]. Its point falls below zero and misses +5. The T1 machine win row is +5.0 [+0.3, +9.7] before adjustment. The locked interval rules govern all three rows. No tier establishes A2 family superiority. B favors the full-trace recipe only at T1, where the point clears +3 and the lower bound clears zero. This comparison changes both the targets and their histories.

## Per level and outputs

Correct counts, each out of 300, are fp16 271. In uniform / old knapsack / grid / full trace / prefix order they are T1 0 / 216 / 210 / 231 / 216, T24a 269 / 269 / 265 / 267 / 269, and T24c 0 / 252 / 259 / 264 / 259. Progressive at T24a scored 271. These counts agree with the final tables.

At T1, level 4 accounts for eight of the 15 net gains against old knapsack. Level 5 ties. Counting & Probability loses one item and Geometry gains four. At T24a the full recipe loses three Counting & Probability items against old knapsack. At T24c it gains four in that subject. The following tables give full trace minus each rival and recomputed descriptive paired 95% intervals. Failure-type rows select IDs showing that outcome in any arm. Those rows overlap and describe outcomes after generation. The level and subject rows partition the same 300 items.


### T1

| Item subset | n | uniform | knap | grid | knap_short |
|---|---:|---|---|---|---|
| 1 | 27 | 92.6 [81.5, 100.0] | 7.4 [-7.4, 22.2] | 3.7 [-7.4, 14.8] | 7.4 [-7.4, 22.2] |
| 2 | 56 | 85.7 [76.8, 94.6] | 1.8 [-7.1, 10.7] | 3.6 [-5.4, 14.3] | -1.8 [-8.9, 3.6] |
| 3 | 64 | 87.5 [79.7, 95.3] | 6.3 [0.0, 14.1] | 6.3 [-1.6, 15.6] | 10.9 [4.7, 18.8] |
| 4 | 81 | 76.5 [66.7, 85.2] | 9.9 [0.0, 19.8] | 11.1 [1.2, 21.0] | 8.6 [-1.2, 18.5] |
| 5 | 72 | 55.6 [44.4, 66.7] | 0.0 [-11.1, 11.1] | 6.9 [-4.2, 18.1] | 0.0 [-11.1, 11.1] |
| Algebra | 72 | 90.3 [83.3, 95.8] | 1.4 [-6.9, 11.1] | -1.4 [-11.1, 6.9] | 1.4 [-6.9, 11.1] |
| Counting & Probability | 23 | 69.6 [52.2, 87.0] | -4.3 [-21.7, 13.0] | 0.0 [-13.0, 13.0] | -4.3 [-21.7, 13.0] |
| Geometry | 26 | 65.4 [46.2, 84.6] | 15.4 [0.0, 34.6] | 19.2 [3.8, 34.6] | -3.8 [-11.5, 0.0] |
| Intermediate Algebra | 57 | 63.2 [50.9, 75.4] | 3.5 [-7.0, 14.0] | 5.3 [-5.3, 15.8] | 7.0 [-5.3, 19.3] |
| Number Theory | 37 | 75.7 [62.2, 89.2] | 0.0 [-13.5, 13.5] | 5.4 [-8.1, 18.9] | 2.7 [-8.1, 13.5] |
| Prealgebra | 50 | 90.0 [82.0, 98.0] | 8.0 [2.0, 16.0] | 8.0 [0.0, 18.0] | 10.0 [2.0, 18.0] |
| Precalculus | 35 | 68.6 [51.4, 82.9] | 14.3 [-2.9, 31.4] | 22.9 [5.7, 40.0] | 17.1 [0.0, 34.3] |
| correct | 283 | 81.6 [77.0, 85.9] | 5.3 [0.4, 10.2] | 7.4 [2.5, 12.4] | 5.3 [0.4, 10.2] |
| wrong_answer | 50 | 24.0 [12.0, 36.0] | -4.0 [-20.0, 12.0] | 0.0 [-14.0, 14.0] | -2.0 [-14.0, 10.0] |
| cap_open_think | 300 | 77.0 [72.0, 81.7] | 5.0 [0.3, 9.7] | 7.0 [2.3, 11.7] | 5.0 [0.3, 9.7] |
| cap_after_think | 28 | 32.1 [14.3, 50.0] | 3.6 [-17.9, 25.0] | 10.7 [-7.1, 28.6] | 0.0 [-21.4, 21.4] |
| no_boxed | 24 | 70.8 [50.0, 87.5] | 25.0 [0.0, 50.0] | 16.7 [-8.3, 41.7] | 4.2 [-16.7, 25.0] |

### T24a

| Item subset | n | uniform | knap | grid | knap_short | prog |
|---|---:|---|---|---|---|---|
| 1 | 27 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| 2 | 56 | 0.0 [0.0, 0.0] | 1.8 [0.0, 5.4] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| 3 | 64 | -1.6 [-4.7, 0.0] | 0.0 [-4.7, 4.7] | 0.0 [-4.7, 4.7] | 0.0 [-4.7, 4.7] | -1.6 [-4.7, 0.0] |
| 4 | 81 | -1.2 [-6.2, 3.7] | -3.7 [-9.9, 1.2] | -1.2 [-6.2, 3.7] | -2.5 [-7.4, 2.5] | 0.0 [-3.7, 3.7] |
| 5 | 72 | 0.0 [-8.3, 8.3] | 0.0 [-8.3, 8.3] | 4.2 [-4.2, 12.5] | 0.0 [-8.3, 8.3] | -4.2 [-13.9, 4.2] |
| Algebra | 72 | -2.8 [-6.9, 0.0] | -2.8 [-6.9, 0.0] | -1.4 [-6.9, 2.8] | -2.8 [-6.9, 0.0] | -2.8 [-6.9, 0.0] |
| Counting & Probability | 23 | -8.7 [-30.4, 13.0] | -13.0 [-30.4, 4.3] | -8.7 [-26.1, 8.7] | -8.7 [-21.7, 0.0] | -8.7 [-21.7, 0.0] |
| Geometry | 26 | 3.8 [0.0, 11.5] | 3.8 [0.0, 11.5] | 11.5 [0.0, 23.1] | 7.7 [0.0, 19.2] | 3.8 [0.0, 11.5] |
| Intermediate Algebra | 57 | 1.8 [-5.3, 8.8] | 3.5 [-5.3, 12.3] | 3.5 [-3.5, 10.5] | 0.0 [-8.8, 8.8] | 0.0 [-8.8, 8.8] |
| Number Theory | 37 | 2.7 [0.0, 8.1] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| Prealgebra | 50 | 0.0 [0.0, 0.0] | 2.0 [0.0, 6.0] | 0.0 [0.0, 0.0] | -2.0 [-6.0, 0.0] | -2.0 [-6.0, 0.0] |
| Precalculus | 35 | -2.9 [-8.6, 0.0] | -2.9 [-8.6, 0.0] | 0.0 [-8.6, 8.6] | 2.9 [-5.7, 11.4] | 0.0 [-8.6, 8.6] |
| correct | 283 | -0.7 [-3.5, 2.1] | -0.7 [-3.5, 2.1] | 0.7 [-2.1, 3.5] | -0.7 [-3.5, 2.1] | -1.4 [-3.9, 1.1] |
| wrong_answer | 50 | 0.0 [-12.0, 12.0] | -4.0 [-14.0, 6.0] | -4.0 [-14.0, 6.0] | -6.0 [-14.0, 2.0] | -6.0 [-14.0, 2.0] |
| cap_open_think | 300 | -0.7 [-3.3, 2.0] | -0.7 [-3.3, 2.0] | 0.7 [-2.0, 3.3] | -0.7 [-3.3, 2.0] | -1.3 [-3.7, 1.0] |
| cap_after_think | 28 | -7.1 [-25.0, 10.7] | -14.3 [-32.1, 0.0] | -7.1 [-25.0, 10.7] | -10.7 [-28.6, 7.1] | -10.7 [-25.0, 3.6] |
| no_boxed | 24 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 4.2 [0.0, 12.5] | 4.2 [0.0, 12.5] |

### T24c

| Item subset | n | uniform | knap | grid | knap_short |
|---|---:|---|---|---|---|
| 1 | 27 | 96.3 [88.9, 100.0] | 3.7 [0.0, 11.1] | 3.7 [0.0, 11.1] | -3.7 [-11.1, 0.0] |
| 2 | 56 | 92.9 [85.7, 98.2] | 0.0 [-5.4, 5.4] | -1.8 [-5.4, 0.0] | -1.8 [-5.4, 0.0] |
| 3 | 64 | 93.8 [87.5, 98.4] | 1.6 [0.0, 4.7] | 1.6 [0.0, 4.7] | 4.7 [0.0, 10.9] |
| 4 | 81 | 85.2 [76.5, 92.6] | 3.7 [-3.7, 12.3] | -3.7 [-11.1, 3.7] | -2.5 [-8.6, 3.7] |
| 5 | 72 | 79.2 [69.4, 87.5] | 9.7 [1.4, 18.1] | 9.7 [1.4, 18.1] | 8.3 [0.0, 16.7] |
| Algebra | 72 | 97.2 [93.1, 100.0] | 1.4 [-2.8, 6.9] | 4.2 [-1.4, 11.1] | 0.0 [-4.2, 4.2] |
| Counting & Probability | 23 | 95.7 [87.0, 100.0] | 17.4 [4.3, 34.8] | 13.0 [0.0, 26.1] | 8.7 [0.0, 21.7] |
| Geometry | 26 | 80.8 [65.4, 96.2] | 7.7 [0.0, 19.2] | 3.8 [0.0, 11.5] | 0.0 [-11.5, 11.5] |
| Intermediate Algebra | 57 | 78.9 [68.4, 89.5] | 7.0 [-3.5, 17.5] | 1.8 [-7.0, 10.5] | 7.0 [-1.8, 17.5] |
| Number Theory | 37 | 86.5 [75.7, 97.3] | 0.0 [-8.1, 8.1] | -2.7 [-8.1, 0.0] | 0.0 [-8.1, 8.1] |
| Prealgebra | 50 | 92.0 [84.0, 98.0] | 0.0 [-6.0, 6.0] | -4.0 [-10.0, 0.0] | 0.0 [-6.0, 6.0] |
| Precalculus | 35 | 80.0 [65.7, 91.4] | 2.9 [-5.7, 11.4] | 0.0 [-11.4, 11.4] | -2.9 [-11.4, 5.7] |
| correct | 283 | 93.3 [90.1, 96.1] | 4.2 [0.7, 7.8] | 1.8 [-1.4, 4.9] | 1.8 [-1.4, 4.9] |
| wrong_answer | 50 | 50.0 [36.0, 64.0] | 6.0 [-6.0, 18.0] | -6.0 [-16.0, 4.0] | -4.0 [-16.0, 6.0] |
| cap_open_think | 300 | 88.0 [84.3, 91.7] | 4.0 [0.7, 7.3] | 1.7 [-1.3, 4.7] | 1.7 [-1.3, 4.7] |
| cap_after_think | 28 | 64.3 [46.4, 82.1] | 17.9 [0.0, 35.7] | 14.3 [0.0, 32.1] | 10.7 [-7.1, 28.6] |
| no_boxed | 24 | 75.0 [58.3, 91.7] | -4.2 [-16.7, 8.3] | -4.2 [-20.8, 12.5] | -8.3 [-20.8, 0.0] |

### Termination, answers and model signals

| Tier | Cap → correct | Correct → cap | Finished wrong → correct | Finished correct → wrong | Net correct | Net cap contribution |
|---|---:|---:|---:|---:|---:|---:|
| T1 | 23 | 10 | 11 | 9 | +15 | 13/15 |
| T24a | 6 | 7 | 1 | 2 | −2 | no positive gain |
| T24c | 15 | 3 | 4 | 4 | +12 | 12/12 |

These are Rule C counts for full trace relative to old knapsack. The registered termination criterion holds at T1 and T24c. At T1 the full recipe finishes before the cap on 87% versus 81% for old knapsack, while wrong-answer frequency increases from 6.7% to 9.0%. T24a has 94.3% finishing on both. At T24c finishing rises from 89.3% to 95.7%. T1 and T24c uniform hit the cap in open thinking on all 300 items. The finalizer defines finished as “did not hit the cap,” which includes 29 no-boxed outputs across the run. Item 106 at T24c illustrates the distinction. Old knapsack stops after 2,235 tokens with an unclosed box around the right fraction, while full trace supplies a parseable 4/3 in 2,187 tokens.

On T1 item 142, old knapsack gives the correct 28,800 in 13,082 tokens, with median margin 3.12 and entropy 0.468. Full trace reaches the 16,384 cap with no answer despite a larger margin of 12.62 and lower entropy of 0.046. For the same gold, T1 grid emits twice five-factorial squared times one-factorial, and T24c old knapsack emits twice five-factorial squared. Both equal 28,800 and both receive wrong_answer. On T24a item 214 full trace gives 115 in 11,541 tokens against the gold 110. Old knapsack gives 110 in 5,447 tokens. These cases distinguish nontermination, grading misses, and genuinely wrong completed answers.

## Validity

- **Pass — coverage.** The 5,100 unit records cover 17 cells with 300 distinct IDs per cell, no duplicates and no missing pairs. The locked branch-(iii) decision uses T24a and T1. The site note dates the T24c addition before reading branch results. Both decisions are reported.
- **Pass — production answer scoring.** Both generation drivers call the E-0074 mathscore.score_ids path. The smoke exercises a correct box, a wrong box and both cap types. Raw answers establish the factorial limitation above. The imported grader implementation is outside this snapshot.
- **Pass — leakage check.** The sampling code draws level 3–5 MATH training problems. The recorded whitespace-normalized comparison against all 500 evaluation prompts reports zero overlaps among 48 calibration candidates. The calibration summary records 48 traces. The J baseline uses GovReport. I inspected the split code and overlap result without independently re-fetching the datasets.
- **Pass — matched baseline and rivals.** Shared item IDs, item seeds, prompt and cap support pairing. The allocation searches charge the same modeled memory at each tier. Arm 2 uses component J marginals, arm 3 searches a grid, and arms 4 and 5 use full versus first-1,024-token per-trace mean drift scores. Progressive applies at T24a. At T24c even the earliest switch costs 15.457 GiB against 14.242 GiB allowed. T1 has no progressive rival by registration.
- **Fail — universal job-to-log verification.** The p1gpu end event matches START 1796902378 and EXIT 1 at 1796907307. The x8c4 log has a START without a matching EXIT stamp in the extracted records. I could not corroborate that exit against a scheduler record or certify every ledger timestamp. All final evaluation cells independently have the required items.
- **Pass — preregistration lock.** The SHA-256 of prereg.md is 7f12651e22c2798381d30fc1c321090d24b6c8b67737a21bcc92b2b2babd58e3, matching prereg.lock.
- **Fail — registered scorer sanity.** The 18 CPU cases pass. On GPU the original 4,096-token comparison passed 13/24 with maximum error 0.00202 against 0.001 nats/token. The revised quantized-only check passed 47/48 with maximum 0.00100764. The subsequent ranking guard passed four qualifying pairs, all on trace 23. Across all pairs 91/120 signs agreed, with zero identical complete rankings on eight traces. These tests distinguish the implemented objective from the decode-exact one.
- **Pass — smoke to production path.** The generation smoke and production lane use run94, with run94pg for progressive. Token IDs match in all four short B1/B8 comparisons for each path. The full scoring lane invokes the smoked score94b after the revised ranking guard. Script identity is supported by the launch paths. A per-job byte-identical source reconstruction was unavailable.
- **Pass — modeled budget. Fail — allocated deployment peak for the R24 full-trace picks.** Real-batch probes use synthetic near-reservation decoding. Every T1 pick fits allocated memory, while only uniform fits reserved memory. At T24a only grid and progressive fit allocated memory, and neither fits reserved memory. At T24c every evaluated pick exceeds both caps. Arm 4 peaks at 5.588, 18.960 and 14.511 GiB allocated against 6.235, 18.640 and 14.242 GiB allowed. Reserved peaks are 6.441, 19.189 and 14.752 GiB. The measured 24-row KV component for arm 4 exceeds its modeled allowance by 1.025 GiB at T24a and 0.973 GiB at T24c. These probes establish the overruns even without a full service workload.
- **Pass — aggregate tables.** Paired point estimates and per-arm counts agree with final/tables.md. Neither results/metrics.json nor a result figure nor smoke/manifest.md is present. No independent comparison to those artifacts was possible.
- **Pass — cited method identity.** The PM-KVQ paper exists under the cited title. KIVI and KVTuner titles also check against the linked papers. The broader related-work index supplies context. No numerical reproduction target or tolerance is registered. [PM-KVQ](https://arxiv.org/abs/2505.18610) · [KIVI](https://arxiv.org/abs/2402.02750) · [KVTuner](https://proceedings.mlr.press/v267/li25dd.html)

## Against published work

The actual progressive arm runs Qwen3-8B with uniform W4, group-128 KV4 and a KV4-to-KV2 switch at 11,776 tokens under a modeled 24-row total-memory budget. It achieves 271/300 (90.33%) on MATH-500. The published DeepSeek-R1-Distill-Llama-70B AIME-2024 comparison reports 64.79% with PM-KVQ and 51.88% with KIVI at a 2-bit KV target, a gain of 12.91 points. The paper uses its full allocation and calibration method at batch 12 or 16. The difference between studies and its uncertainty have no common estimand. Reproducing that advantage remains open. The registered experiment makes no claim to reproduce the additional paper-specific benchmarks in related.md. [Published comparison](https://nicsefc.ee.tsinghua.edu.cn/nics_file/pdf/716c42fa-d7f1-4fd9-b74d-ab279456d2d8.pdf#page=8)

```audit
pass: true
verdict: hold
interval: "A, full trace minus old knapsack, simultaneous 95% in percentage points, exact empirical paired bootstrap: T1 +5.0 [-0.7, +10.7], T24a -0.7 [-4.0, +2.7], added T24c +4.0 [0.0, +8.0]."
full_run_verified: true
scope: "Production-scored Qwen3-8B answers on the common 300 MATH-500 items at a 16,384-token cap, for allocations selected by the implemented objectives under the modeled budget. Replacement is unresolved. The full-trace recipe beats the prefix recipe at T1 only."
published:
  - {ref: "PM-KVQ, 70B AIME-2024", published: "64.79% vs KIVI 51.88%", ours: "90.33% for the T24a schedule transfer", diff: "not estimable", status: "not comparable", note: "Different model, task, weight precision, calibration and budget. No registered reproduction tolerance."}
blocking: []
nonblocking:
  - {class: D, flip: "modeled hold -> modeled hold; R24 deployment feasibility fails for arm 4", bound: "Allocated peak exceeds tolerated cap by 0.320 GiB at T24a and 0.270 GiB at T24c.", finding: "A modeled fit cannot authorize either 24-row deployment.", fix: "Use measured fit for deployment decisions and retain the modeled-budget scope for A."}
  - {class: V, flip: "hold -> hold for the implemented scorer", bound: "13/24 passed the original exactness check; only 91/120 component pairs agreed in sign in the later guard data.", finding: "The observed picks do not establish what a decode-exact drift objective would select.", fix: "Name the simulated objective and retain the failed exactness gate with the result."}
  - {class: V, flip: "hold -> hold on production-scored accuracy", bound: "Item 142 alone lowers T24c full-minus-knapsack from 4.00 to 3.67 points and T1 full-minus-grid from 7.00 to 6.67 if mathematical equivalence is credited.", finding: "The production grader rejects correct factorial expressions.", fix: "Qualify the endpoint as production-scored accuracy; support factorial equivalence before using these rows for mathematical correctness."}
```
