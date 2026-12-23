## A. Have we found the root cause?

**Partly. HX1017 appears to win because it changes the effective memory of the model in a useful direction while preserving heads whose information must survive.** We have causal evidence for both benefits and damage. We have yet to explain which individual heads produce them.

My leading account is that reasoning needs two kinds of memory. Some heads retain information needed for subsequent computation and exact reproduction. Others retain a reasoning trajectory that encourages further checking even after sufficient evidence has accumulated. Selectively weakening the latter makes the model advance toward an answer.

The codec supplies this intervention accidentally. E-0192’s `clip3b.py` finds that clipping the largest 6–8% of entries accounts for essentially all the measured two-bit contraction. The median affected head loses half its old content in about 16 writes.

HX1017 plausibly combines three advantages:

- Against W5S, fewer damaging weak updates.
- Against DB7, less exposure to damaging two-bit errors in sensitive heads.
- Against HG7, better preservation of answer-writing precision outside layers 10–17.

**Strongest rival:** forgetting induces a generic preference for shorter reasoning, while the allocation independently minimizes ordinary computation damage. No specialized memory of previous reasoning or redundant verification is required.

## B. What existing records establish

I matched the individual scores in `E-0193/res/pu_d{n,c}{RSR,F3}_math.jsonl` by item and seed.

| Natural outcome | Cases | Loser recovered by forced close |
|---|---:|---:|
| HX1017 right, FP16 wrong | 47 | 43 |
| FP16 right, HX1017 wrong | 11 | 4 |

Of the 47 HX1017-only successes, **46 FP16 generations hit the cap**. After forcing, each arm wins seven discordant cases. This strongly supports delivery as the MATH advantage.

Other discriminating evidence:

- `E-0191/results/mix191.json` attributes 12.2 of the 13.5 closing points over DB7 to continuation-token choices and only 1.2 to direct stopping probability. Rechecking cues explain about four points (`cue191.json`).
- `E-0192/score5.txt` gives LHa − LDa +5.8 [2.0, 9.8] despite *less* aggregate forgetting. Total contraction alone is inadequate.
- `E-0191/log.md`, step 8, locates 11 closing points against W5S in layers 7–10, 15–16 under the gain-only intervention. The proposed DB7 localization failed.
- `E-0128/results/probes/p73.md` shows that transplanting layers 10–17 improved H7 by 17.9 points. `E-0190/results/ans190.json` independently implicates layer 0 during answer writing, rescuing 9.2 [1.3, 18.4] points on selected HG7 failures.

## C. Cheapest decisive experiments

1. **Force-close saved LUa and exact generations**, as in E-0193. If the +13.1 correctness advantage falls below three points, delivery dominates. If ≥6.5 remains with CI above zero, forgetting also improves recoverable answers.
2. **Permute LUa’s contraction constants among matched heads within layers**, preserving their distribution and matching native decay and read magnitude. Use the same prompts and seeds. Selective forgetting predicts the original beats permutation by ≥7 closing points with CI above zero. A difference bounded within ±3 supports generic shortening.

## D. Accuracy-free head property

Measure the **signed influence of old information on subsequent token choices**. On identical calibration histories, attenuate contributions older than 16 writes. Measure changes in odds of advancing versus reconsidering, alongside damage to exact copying and ordinary continuation likelihood.

A head may forget when attenuation encourages advancement with little collateral damage. Freeze these scores before predicting the direction of contraction swaps in a held-out plan. Require ≥75% correct directions across independent swaps, with confidence above chance.

## E. Prior work

`knowledge/literature/map.jsonl` identifies *Forget Faster, Think Shorter* (2611.40077) and *Cannot Forget, Cannot Stop* (2612.29580). Faster recurrent decay improving generation and stalled rounding preventing termination are already reported. The potential novelty is predicting **which low-bit head assignments produce beneficial forgetting versus destructive information loss**, including the sign reversal relative to BF16.

## F. Unsupported claims

We cannot claim global optimality, improved underlying reasoning, a proven verification-memory circuit, or that DB7’s residual is purely random noise. Its mean-law test remains open. The official parser finds 21 HG7 case-only errors, not 24. ZebraLogic’s opposite result also precludes a universal benefit from forgetting.