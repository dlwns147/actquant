# Research review 1225-2145

## Recommendation

**Let step 92 finish, then stop cutting by head sets and turn the mean law into the width cost itself.** Build a 7 MB plan from the law table alone, without HX1017, and test it against HX1017 and against "DB7's widths plus unbiased rounding".

Why now:

1. **The cause now sits in a quantity that exists for every head and width without any benchmark.**
   - With no residual at all, DB7's mean law alone gives 54.3 right by 8,192 against 77.0 for the exact state. HX1017's law gives 76.3 (r1079, 20:43).
   - The law carries 1.01 of the 21.8-point lead.
   - Under the deadline the law carries the solving part too: 92.4 against 80.8, exact 93.8 (r1081, 21:32).
   - The residual is small next to it: about 2 to 7 points naturally, 1.7 [0.2, 3.5] in HX1017 under the deadline, and about 10 items in each plan on the 122 common items (p42, 21:44).
   - The laws are composed from uniform-width maps (`plan.md`, step 91 limits), so a table of a, b, c per head and width should already be on file. That is the raw material of the benchmark-free cost the goal asks for (`goal_card.md`, G-80).

2. **Step 92 as planned leads back into hindsight sets.**
   - Its K56 and F16 arms are heads picked by comparing with HX1017; the plan itself says "this explains, it is not a rule" (`plan.md`, step 92).
   - Its unfrozen continuation is the reverse arm on HX1017 and more cuts.
   - The last three days produced the same kind of object each time: 22, 17, 28, 76, 187, and now 56 and 16 heads. None can price a width in a plan that was never compared with HX1017.

3. **The one-sided rule from the law has already been tried and falls short.**
   - A2 is "least loss of old content, compensated" (`plan.md`, step 59 area).
   - It is 9.2 behind HC naturally and loses maths under the deadline twice: -3.4 on development (r1031) and -6.0 [-11.5, -0.5] on never-used items (r1062).
   - The 20:37 and 21:44 entries say why a one-sided rule is wrong: b acts on native decay and erasure, so HX1017's weaker b in slow heads is extra keeping, and by count HX1017 keeps more than DB7.
   - My hypothesis, not on file: what matters is the two-sided mismatch of each head's memory against the exact state's, too short or too long. DB7 is too short in the 56 heads. A2 may be too long, which would explain why it does not stop, why A2F repairs it, and why A2R (the same dose in other heads) is worse than none (r1035).

## The test

**Step 0, no GPU, about an hour.**
- Freeze one parameter-free function of (a, b, c) per head and width before looking at any score. My candidate is the distortion of the head's response to a write at lag n, summed over the head's native memory length, signed and two-sided.
- Compute it for every law-only arm on file: EE, H0r, H0c, D0r, D0c, the four step 92 arms, and the earlier ones (FU of step 66; TA, TW, TD, TX of steps 58-59; XL, XA).
- Add A2's and A2R's measured laws.
- Check whether one function orders them the way right-by-8,192 does, natural and under the deadline. Accuracy stays a verdict; no weight is fitted (G-89).
- Also from records: measure the law of DB7 + quad dither and HX1017 + quad, to see whether unbiased rounding cancels the law.

**Step 1, about 10 to 12 GPU-h (my estimate from step 92's 9), 634 items, seed 1, natural and deadline.**
- L7r: a DP at 7 MB under the frozen function, run as a law-only arm, against H0r and D0r.
- L7c: the same widths in the real codec with compensation, against HC.
- DBu: DB7's widths with the unbiased codec on file (quad dither or stochastic rounding), read on the same endpoints. If its 16,384-token texts from E-0170 or E-0173 are on the same items, right-by-8,192 costs nothing.

**What each outcome changes.**
- **L7r within 2 of H0r in both readings, at least 15 above D0r, and L7c within 2 of HC:** the function is the cost model candidate. Confirm with two seeds and never-used items, then go to 5 MB, where no accuracy-picked plan exists and the rule has to earn its place.
- **Step 0 cannot order the arms on file, or L7r fails while H0r passes:** the law is the cause but not additive per head. Then step 92's interaction reading matters, and the reverse arm on HX1017 is the right next cut.
- **DBu within 2 of HC:** a published remedy removes the gap at 7 MB. Unbiased rounding becomes the strongest method, widths matter only through the residual, and the cost model must be shown at smaller budgets.

## Against continuing, and the strongest alternative

**Continuing.** Step 92 is valid and cheap; read it by its frozen rule. Its result becomes one more retrodiction target for step 0. Do not launch the reverse arm or more head cuts before step 0.

**Strongest alternative nobody has measured on these endpoints: cancel the law instead of pricing it.**
- The [Nemotron 3 Super report](https://arxiv.org/html/2604.12374) (section on Mamba state quantization, opened) describes the same signature in another hybrid. Casting the state cache to FP16 with round-to-nearest left accuracy flat (72.9 to 73.2) but raised verbosity by 37 to 40 %. The authors attribute it to rounding bias that compounds through the recurrence, and stochastic rounding brought verbosity back to within 2 %.
- That is "delays the stop, barely changes the answer" with an unbiased-rounding fix. It supports the problem mattering outside this project, and it names the rival any law-based rule must beat.
- The records already hint at it at the cap: DB7 + subtractive quad dither is 68.4 / 70.7 against DB7's 53.2 / 66.8 (`goal_card.md`, E-0170).
- The cheapest observation is the DBu arm above plus the law of the dithered plans.
- The other sources the search returned I did not open, so I do not cite them.

## Progress

**Six hours (15:48 to 21:44).** About 65 runs, steps 83 to 92. Both of the last review's directions were tested and both changed the picture.

- **Step 85 (r1031):** under one deadline, added forgetting is worth nothing: A2F - A2u -0.8 [-1.8, 0.2] against +9.9 naturally. The 15:00 claim "the cause is found" would have been wrong, and it was rightly not sent.
- **Step 83 (r1033):** the place of the noise is not shown, +0.8 [-1.4, 3.0]. The 6-bit band map was correctly not run.
- **Step 84 (r1035):** which heads forget matters, +12.8 [10.4, 15.2].
- **Steps 87 and 88 (r1039, r1059, r1062):** about five sixths of HX1017's lead over DB7 is stopping. The rest is real solving: +18 items [10, 27] with an exact reader.
- **Never-used items (r1062):** the cause is confirmed pooled (+22.1 to +5.9) but not on hard maths, where the deadline gap is +11.0. The remedy "keeping map plus deadline" is not confirmed (-1.6, maths -6.0).
- **len90 (19:11):** DB7 is 24.8 below the exact state and HX1017 is 3.0 below. HX1017's lead is damage avoided, not a benefit added.
- **Step 91 (r1079, r1076, r1081):** the damage is the mean law, for stopping and for solving.

**Three days.**
- 12-22: local fidelity does not predict completion.
- 12-23: the write law matters more than widths.
- 12-24: forgetting helps thinking and harms answering.
- 12-25 morning: forgetting plus middle-band noise.
- 12-25 evening: both of those are consequences. The cause is DB7's systematic law, and HX1017 is the plan whose law happens to be near the exact one.

**What the last direction established and left open.**
- Established: right answers under one deadline is the correct quality measure, and forgetting is a stopping remedy only.
- Open: which part of the law does the damage (step 92). Also not understood: D0r breaks more JSON without the residual than with it (5.0 against 0.6 points, 21:32).
- Never tested: any rule that builds a plan from the law without HX1017; an unbiased codec on these endpoints; anything in bytes below 7 MB.

**Root cause of the stall.** It is not speed. Until 19:14 every arm ran the real codec, so law and residual moved together, and three explanations were built and withdrawn in a day. Step 91 was the first test that replaced a part by its ideal version against the exact state, and it settled in two hours what the head-set contrasts had not. The remaining weak link is the step from cause to rule: explanations are still stated as sets of heads found by contrast with HX1017.

## Uncertainties

- Step 91 is development items, one seed. The never-used confirmation of "the law carries it" is owed.
- That a per-head, per-width law table is on file is my inference from one line of `plan.md`; I did not open the table.
- The two-sided memory function is my hypothesis and may not order the arms; step 0 is there to find that out for nothing.
- Compensation shifts a as well (21:00), so the compensated law table must be measured, not composed.
- I do not know why published Weyl dither and stochastic rounding were dropped in E-0175; if they lost on bytes or speed, DBu should use quad dither.
- The quad dither applies to 2-bit heads only by an earlier note, so it may not cancel the law everywhere.
- I read `log.md` from 15:50, `plan.md` steps 91 and 92, the goal card, `gap.md`, `last.md` and the decisions rows. I opened no raw score tables and ran nothing. Step 92 was unread at the cutoff.

Sources:
- [Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning](https://arxiv.org/html/2604.12374)

```review
direction: {next: "Read step 92 by its frozen rule, then make the mean law the width cost: freeze one parameter-free, two-sided function of each head's measured law (a, b, c per width), check with no GPU that it orders every law-only arm on file, then build a 7 MB plan from it by DP without HX1017 and run it beside DB7's widths with unbiased rounding. No reverse arm or further head cuts before that.", why: "The whole lead of HX1017 over DB7, stopping and solving, is in the deterministic mean law, which exists per head and width without a benchmark; yet every explanation so far is a set of heads found by contrast with HX1017 and cannot price a width. The one-sided keeping rule (A2) already falls short on maths twice. A published report shows the same signature (biased rounding of a recurrent state raises verbosity, unbiased rounding removes it), so unbiased rounding at DB7's widths is the rival to beat.", evidence: "E-0194 log.md: r1079 law alone DB7 54.3 / HX1017 76.3 / exact 77.0, share 1.01; r1081 deadline 80.8 / 92.4 / 93.8; r1076 compensated DB7 law 68.9, complete 76.7 vs 77.0; r1031 A2F - A2u -0.8 [-1.8, 0.2] under deadline; r1035 A2F - A2R +12.8; r1062 A2u - HC maths -6.0 [-11.5, -0.5]; 20:37 and 21:44 entries (HX1017 keeps more, b acts on decay); goal_card.md DB7 + quad dither 68.4 / 70.7 vs 53.2 / 66.8; arXiv 2604.12374 state-cache section", test: "Step 0, no GPU: the frozen function against right-by-8,192 (natural and deadline) of all law-only arms on file, plus the measured law of the dithered plans. Step 1, 634 items, seed 1, natural and deadline: L7r (DP plan, law only) vs H0r and D0r; L7c (real codec, compensated) vs HC; DBu (DB7 widths, unbiased codec) vs HC", cost: "0 GPU-h for step 0; about 10-12 GPU-h for step 1 (estimate from step 92's 9)", decide: "if L7r is within 2 of H0r in both readings and L7c within 2 of HC then the function is the cost model candidate: two seeds, never-used items, then 5 MB; if DBu is within 2 of HC then unbiased rounding is the strongest method at 7 MB and the cost model must be shown at smaller budgets; otherwise (step 0 cannot order the arms, or L7r fails while H0r passes) the law is not additive per head and step 92's interaction reading and the reverse arm on HX1017 come next"}
blockers: []
```
