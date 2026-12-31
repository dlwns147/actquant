# What to do next in E-0194: the state quantizer for falling widths (contribution 2), and the next test of the whole method

## 1. What the user wants, and what the results show

The user wants three things (2026-12-30): a principled score and search for lowering KV and state together; a state quantizer suited to widths that fall during generation; and a method that holds on hybrids in general (12-31), not only on Qwen. The user has ruled out several things:
- scores built from "the text does not end", and gains from forgetting credited as allocation (12-26, 12-29);
- hand-set constants and grouping;
- baseline variants beyond the settled ones (12-28 08:18), and arm G (01-01 00:58);
- "our lead comes from rivals using memory badly" as a contribution (12-28 15:50).

**What is established:**
- **The cuts carry the lead at .50.** Our cuts on the rivals' own state code beat every PM-KVQ form: +13.2 to +38.2 at 4K and +7.5 to +20.5 at 8K.
- **Our state code adds nothing in answers.** X minus that arm is −2.5, +4.8 and 0.0.
- **At .60 nothing beats the 5-bit form.** At 8K, X gains +9.6 on puzzles and loses −11.0 on maths. The 5-bit form ends more maths texts (95 against 75 of 182).
- **Rounding once in 9 writes ("fill") lowers KL to .39 of every-write rounding, yet costs answers:** −3.5 at N8 .50 and −4.5 at .60. Puzzles fall −10.1 while maths gains +2.2.
- **The rest of our state code:**
  - the dither raises KL (1.42 to 1.50);
  - the write correction does nothing (.98);
  - only read-shaped rounding (RSR) lowers KL under the real cuts (.88 at 7.5K tokens).
- **The best rounding depends on the model.** Nearest wins at every width on Qwen. Stochastic wins at every width on Falcon-H1R. Nemotron is mixed by width.

**What the facts leave out:** right-among-ended is 95 to 100 % in every arm. On the main tasks, a state code at equal bytes can therefore change accuracy only through how many texts end, which is length. That is the channel the user excluded. It explains why every code change shows in KL and then flips sign between puzzles and maths.

## 2. The cause

There are three rival accounts of "state code gains in KL only":
- **(a) Noise:** the gains are real but too small to see. This predicts no consistent split by task.
- **(b) Answers only reach a code through length:** the task-opposed effects cancel. This predicts opposite signs on puzzles and maths every time the code changes. On file: fill gives −10.1 / +2.2; X against the 5-bit form gives +9.6 / −11.0; X against Op at 8K .50 gives +9.2 / −0.5.
- **(c) The code is wrong for the model.** This predicts that the best code differs by family, which steps 363 and 373 show.

**(b) is best supported on Qwen.** On content, the ceiling is small: exact state minus our queue on the counters is +2.06 [0.43, 3.67] lines, and the 8-bit start alone is +0.31. **(c) is where a code still matters.** On Falcon-H1R, the 8-bit state store is .948 of the starting codes' KL, and stochastic rounding halves the queue's KL (.534).

## 3. What follows: the state quantizer, and the first test

**The method.** Read error under rounding rule r, at width b, for head h:

R_r(b,h) = σ²_W,r · (1 + 2 Σ_k ρ_r,k · a_h^k)

- σ²_W,r is the per-write rounding error weighted by W. W is the decay- and erase-propagated read Gramian, the same W as RSR-W in E-0190 r2.
- ρ_r,k is the lag-k correlation of successive errors, measured on calibration texts.

Choose the rule with the least R. Nothing is hand-set: SR's variance is about twice nearest's (Δ²/6 against Δ²/12), so SR wins exactly when the nearest-rounding coherence factor κ = (1 + 2Σρ a^k) exceeds about 2 × the RSR/nearest variance ratio. The fit to falling widths is that Δ grows at a cut, so κ can rise with the cut, and the rule may switch rounding at that moment. Nemotron's pattern (SR fine at 8 bit, nearest better at 4 and 3) is that case.

**The case where it parts from published work.** The published decay mask (2611.12127; owed 45) gives stochastic rounding to slow-decay heads. On Qwen this rule predicts nearest, and the data agree (SR 1.6 to 26 × worse). 2611.01864 states the trade but gives no criterion; the live search found none.

**The test** (owed 53, done per model and width rather than per head, since a per-head choice earned nothing: SB/SS 1.054):
- Measure κ and σ²_W for nearest, SR and RSR-W on 8 calibration texts, separate from the verdict texts of steps 363a and 373. Do this for Qwen, H1R and Nemotron at 8/6/4/3/2 bit, using one stored-path replay pass per model (about 2 GPU-h).
- Predict log(KL_SR / KL_nearest) for each cell and compare with the 15 measured cells on file. The published decay mask runs beside as the rival.

**What kills it:** the predicted winner is wrong in 3 or more of the cells the grid decided, or the median ratio is off by more than 2×.

**After each outcome:**
- **Pass:** the rule becomes X's state code on every model. Then run H1R real queues at .50, then coupled-fork answers on H1R (owed 33).
- **Fail:** contribution 2 is closed under our conditions; the code stays nearest + PW, and the work goes to the score.

**M and U.** M = 3 points (the project's bar). On Qwen main tasks, U ≈ 0 outside length (95 to 100 % right among ended). On Qwen counters, U = 2.06 [0.43, 3.67] (step 339), which is below or straddling M: closed on Qwen. On H1R, U is unknown. Gap.md says the cheapest measurement comes first, and this test, then the coupled forks, is that measurement.

**The whole-method test after that.** The .60 tie with the 5-bit form has no uncompressed row on these items, so its room is unknown. The researcher asked the user for that row and has had no answer. The next step for the whole method is that row, before any .60 claim.

## 4. Not to be done now
- No more code variants scored on Qwen main-task answers. Only length can move them; fill already showed that.
- No dither. Step 377's decision "dither stays" was wrong: at 7.5K, RSR without dither is .88 [.81, .95], and the dither raises KL at held widths. It also contradicts the 12-30 decision that dither and correction leave the general method.
- No write correction as a claim. Its ablation is done and null (+3.0 n.s., KL .98), which is what the user asked for on 12-28.
- No cutting of queue slots (V arm: −5.0, −8.2).

**Which owed items stand:**
- **Lost their reason**, now that fill is out of the method: 1, 2, 8, 12, 13 and 19.
- **Must come with the test:** 45 (the published mask).
- **Must come before any row is called the published method:** 43.
- **Done:** 57, by steps 372 and 376.

## 5. What was asked
As posed, contribution 2 (a code for falling widths) has no measured problem particular to falling widths. Every loss on file also occurs at held widths. The right question is: which rounding a hybrid's state needs at each width, predicted without accuracy. The nearest published work, 2611.01864 and 2609.39185, has the coherence mechanism but no rule that predicts the winner by model and width.

**A question only the user can answer:** may the claim of contribution 2 rest on KL and other hybrids, since on Qwen's main tasks a state code can only change answers through text length?

Requirements:
- 2026-12-30 20:29, contribution 2: the read-error rule R_r(b,h) is proposed as the state quantizer.
- 2026-12-31 02:27, a method for hybrids in general: the test runs on Qwen, H1R and Nemotron.
- 2026-12-26 02:44 and 2026-12-29 15:1x, no score made from "the text does not end": the rule uses KL and read error only, and length is named as the reason code variants are not scored in answers on Qwen.
- 2026-12-28 05:55, no heuristics: the threshold comes from the variance ratio of the two rounding rules.
- 2026-12-28 15:50, the lead over rivals is no contribution: the code is judged against Op, not against the rivals.
- 2026-12-28 09:30, write-correction ablation: it is done and null, so it is dropped from the claim.
- 2026-12-28 08:18, baselines only in their settled form: no new baseline variants.
- 2027-01-01 00:58, arm G is measured no more: none is proposed.

Sources:
- [arXiv 2611.01864](https://arxiv.org/pdf/2611.01864)
- [arXiv 2609.39185](https://arxiv.org/pdf/2609.39185)
- [arXiv 2611.12127](https://arxiv.org/pdf/2611.12127)
- [arXiv 2610.15139](https://arxiv.org/pdf/2610.15139)
