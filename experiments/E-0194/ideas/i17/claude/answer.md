# What to do next in E-0194: what makes a falling 2-bit state cost more than its price says

## 1. What the user wants, and what the results show

The user's latest direction (12-30 20:29) names three contributions:
1. A score and a search for dynamic KV + state mixed precision.
2. A quantization method for the state under dynamic mixed precision.
3. Whatever else sets the goal apart.

The user has ruled out or doubted:
- heuristics, and scores built from "the text does not end" (12-26, 12-28);
- gains from forgetting or earlier ending being credited to the allocation (12-29);
- published parts mixed together and presented as ours (12-28);
- token positions (12-29);
- grouping heads (12-27);
- accuracy inside a score (12-28 21:44);
- "change a plan and see" runs (12-23, 12-26).

They want the cause first and a solution that follows from it (12-28 21:48).

What the results establish:
- **Write rule.** Folding queued writes into the matrix once every 9 writes ("fill", published as PACE and LeapQuant) lowers the KL to the exact state to .38–.60 of rounding at every write. Under fill, prices are right at 6, 4 and 3 bit (.90–.97 of measured).
- **No gain in answers on the main tasks.** The frozen verdict on fill is negative: G − X −3.5 at 8K .50, and puzzles −10.1 at .60. The only gains are +3.8 on our own counters task (mostly the asked form kept) and +2.9 (open) on KOR logic.
- **The 2-bit state step dominates.** Its damage is 237 against 12.5 at 3 bit, and the price under fill underestimates it by 1.49×.

What the facts sheet leaves out (results rows 470–473, 394, 418):
- 162 slow heads carry 95% of the 2-bit damage.
- The 76 slow heads at 2 bit, **each alone**, measure 6.92 against 2.64 priced, on fixed texts. Cutting them together adds only 1.32× on top of that.
- The "×5 price" patch was retired without explaining the gap.
- Plan XW (slow heads at 2 bit from the first token) gains +21 points, but its right-among-ended rate falls from 96.7 to 84.4. That gain is forgetting and earlier ending, which the user does not credit.

Still unexplained: why a single slow head lowered to 2 bit during the text costs about 2.6× its first-order price.

## 2. Cause

Three explanations compete:

- **(A) Interaction among heads.** It predicts the gap appears only when heads are cut together. Measured: 1.32× together against 2.6× alone, so it is a minor part.
- **(B) Feedback through the model's own words.** It predicts no gap on fixed texts. The 2.6× was measured on fixed texts, so B is ruled out for this gap.
- **(C) A systematic error, not noise, in slow heads after a mid-text drop.** The fold at 2 bit shrinks what the head has stored. On record: the stored scale is .27 of the unrounded one, old content is lost, and the damage builds over about 1,000 tokens.

C is the best supported. The price, half the squared first-order effect, assumes an error with zero mean that does not compound. A shrinkage that persists in a head that decays slowly adds up over time, so its cost grows faster than the price. C also fits the 1.49× underpricing at 2 bit while 3–6 bit are priced right.

This problem exists only when widths fall during the text. A head cut mid-text holds a large accumulated content that the coarse grid cannot carry. A head at 2 bit from token 0 never holds that much, and the result is forgetting (XW) instead.

## 3. What follows from it

**Method: gain-matched fold.** At every fold, for each row of a state head:
- quantize with the present codec (fill, dither as deployed), giving dequantized codes q̂ in step units;
- replace the row's stored scale with the least-squares gain s* = ⟨x, q̂⟩ / ⟨q̂, q̂⟩, where x is the unrounded row.

It adds no bytes, because the scale slot already exists. It costs 128 multiply-adds per row per fold, fused into the fold kernel. It applies at every width, so no width-specific constants are needed. Where errors have zero mean (6–3 bit) it should change little.

How it joins the score and search (contribution 1): the codec is the thing that makes the one first-order price true at every rung. The single queue then needs no ×5 patch and no separate codec axis. The test of that link is that price and measured damage agree at 2 bit.

**The one test to run first.** No generation is needed, under 1 GPU-hour. Use step 298's 8 held texts with X's last N4 .50 plan, under fill, and lower each of the 76 slow heads alone to 2 bit. Four arms:
1. the present fold;
2. an oracle that rescales each row's norm to the exact state (the upper bound for C);
3. the gain-matched fold;
4. the price recomputed under arm 3.

Kill rule:
- If the oracle removes less than 30% of the gap between measured and priced damage, C is dead.
- If the gain-matched fold removes less than half of what the oracle removes, the method is dead.

Forecast: unknown. The 30% and "half of the oracle" bars are my own choice, not derived from the records. The .27 scale points to a large share, but nothing has measured it.

After each outcome:
- **Passes:** reprice the 2-bit rung under the gain-matched fold, check that 6/4/3 bit stay at .90–.97, then compare X with and without the fold on the main tasks at 8K .50. Compare among texts that end as well as over all texts, so that a gain from ending sooner is not credited.
- **C dies:** the gap is in the read, not the magnitude. Ask the three models which mechanism is left.

## 4. What not to do now

- **More answer runs of fill against X on the main tasks.** The frozen verdict is in.
- **Queue length as a third choice (V), or dither at 3 bit.** Both measured worse (−3.3 and −7.0).
- **XW-like early 2-bit plans.** Their gain is forgetting.
- **9B, token positions, LongGenBench.** The user stopped all three.

Owed items:
- Items 1 and 2 (rivals under fill, equal measured peak) must come before any gain of G is credited, but not before this test.
- Item 5 (new texts) applies to the reprice.
- Items 3 and 6 (KOR forced answers) are independent of this test.
- Item 4 waits on step 308.

**Decisions that were wrong:**
- Retiring the ×5 patch (step 298b) was right, but moving on to fill and task search left the 2.6× single-head gap unexplained. That gap is the problem that only falling widths create.
- Treating fill as a candidate for contribution 2 was also wrong: it is published (2610.29545, 2609.38166).

## 5. The particular question, and prior work

The question is right, but it is narrower than it looks. Every rung prices correctly except the slow heads' 2-bit drop, so the method should target that drop.

Nearest published work:
- [Scale-state feedback, 2610.15139](https://arxiv.org/pdf/2610.15139): oracle scales reduce the scale/state feedback loop. It has no width that falls mid-text and no gap between price and damage.
- [BDR, 2610.15709](https://arxiv.org/pdf/2610.15709): repairs lost updates with directed rounding plus a low-rank bypass. It changes the codes, not the gain, and does not test 2 bit in generation.
- [STEPQuant 2609.38169](https://arxiv.org/pdf/2609.38169) and [GGA+PW 2610.39931](https://arxiv.org/pdf/2610.39931): allocation by decay or gradient. Neither makes the price valid after a drop.

I found no paper with a least-squares gain at the fold for a falling-width state. The search was brief.

Question for the user: if the gain-matched fold works on fixed texts, may the main-task verdict count right-among-ended rows separately, so that any gain from ending sooner is set aside?

Requirements:
- 12-30 20:29 "state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법": a codec for mid-text width drops, tied to the score.
- 12-28 21:48 "근본적인 분석을 반영해서 해결책": cause C, tested before the method.
- 12-29 15:1x "망각을 잘해서 정확도를 올리는건 ... 분배랑은 상관 없고": XW not credited; right among ended read separately.
- 12-28 05:23/05:56 "기존 방법들 섞어서 썻다는 느낌" (05:23 and 08:57 on heuristics): fill is not claimed; no hand constants.
- 12-26 02:44 "근본적이고 수학적인 모델링": the price's zero-mean assumption is what fails, and that is tested.
- 12-27 19:33 "묶는건 ... 굳이": single heads, no groups.
- 12-29 23:41 "토큰 단위는 지금 고려할게 아니라니까": no token positions.
- 12-30 13:47 "다른 모델들이랑 같이": the test is offered as one blind answer, not decided here.
