# What to do next in E-0194

## 1. What the user wants, and what the results show

**What the user wants.** The user's latest words set one standing rule: the only progress is the chain *related work → fundamental gap → hypothesis → solution → method* (01-02 15:57). It applies to two contributions:
- **Contribution 1:** a score plus a search for lowering KV and the recurrent state together as the text grows (12-30).
- **Contribution 2:** a way of quantizing the state while its widths fall.

The method must hold for hybrids in general (12-31).

**What the user ruled out:**
- heuristics;
- any score built on whether the text ends (12-26, 12-28);
- added forgetting;
- widening the setting (widths, caps, tasks, V below 2 bit; 01-02 02:10);
- token positions (12-29);
- grouping heads;
- forced endings as a measure.

They doubt that scores in the closeness family (KL, JSD, gradient) can be the last word (01-02 04:00).

**What the results establish:**
- Our method X leads the rivals by reach. It is +5.53 [1.72, 9.52] over PM-KVQ on a 5-bit GGA+PW state at equal measured peak memory. The user rightly calls this a lead from the rivals using memory badly, not a method of ours.
- Texts that end are 95–100 % right in every arm.
- At .50 of the memory, all KV and 617–674 of 768 state heads sit at 2 bit at the wall.
- Which unit is cut first hardly matters. Prices agree at rank .97–.99, and 80 other orders are all within 1 % in KL.
- Lowering the state costs no answers on Qwen (step 432).
- On Falcon, the exact state minus the method with published stochastic rounding is −0.32 [−1.29, 0.56] lines.
- The one thing that earned answers is *when and how finely* cuts are made. Cutting one unit at a time on demand beat cutting in two lots by +2.7 and +4.3.

**What the facts leave out.** Step 438 says "exposure stands", but its own facts say that 2 bit and late in the text are confounded. Nearly all of the excess comes after the lot to 2 bit (+2.42 [1.72, 3.16] per 100 lines, against +0.10 to +0.37 after 4→3). So "the loss grows with the time held at freed bytes" is not yet separated from "late text is simply harder at 2 bit".

## 2. The cause of what stands in the way

Three explanations compete:
- **(a) A flat objective at the floor.** No choice of unit can matter. This predicts that timing does not matter either, beyond bytes.
- **(b) Exposure.** Loss = Σ r_j · (byte-time held at the lower width), with every rate r_j ≥ 0 and no path term. This predicts that taking the same cuts earlier costs more, in proportion to how much earlier.
- **(c) Path dependence.** Re-coding 4→3→2 and the rewritten state make a late cut leave worse data than an early one. This predicts that an earlier cut can tie or beat the lazy one.

(a) is well supported for *which* unit is cut; (b) is the best supported for *when*. If (b) holds, the "as late as possible" claim in s5 makes the lazy schedule pointwise optimal along any chain. The score's only job would then be to order the chain, and the closeness prices already do that. This is why no new score wins: the decision the score was asked to improve carries almost no weight here. If (c) holds instead, a real decision about *when* exists. That is exactly the score that depends on token count which the user asked for (12-26 02:57).

## 3. The one test to run first

**Step 439: shift the same cuts earlier.** Qwen counters at .50, 100 fresh texts × 2 seeds. Fix the chain and the order as in Og: the published GGA head order inside our queue, KV one unit at a time. Four arms:
- **A:** lazy, as run now.
- **B256:** every cut taken 256 tokens earlier than memory forces.
- **B1024:** every cut taken 1,024 tokens earlier.
- **C1024:** only the cuts to 2 bit taken 1,024 tokens earlier; the 4→3 cuts stay lazy.

Peak memory is never higher than in A. The readout is fresh recall slips per 100 lines, read by step 438's frozen reader, plus lines right. Nothing in the readout is based on endings.

**What each explanation predicts:**
- **(b):** B1024 − A > 0, and B1024 − A is about 4 × (B256 − A). C1024 carries at least 80 % of B1024's excess, from step 438's rates per lot.
- **(c):** B or C is at or below A.
- **Late-text difficulty:** B256 ≈ B1024.

**What kills (b):** the upper end of B1024 − A at 0 or below, or B256 above B1024 beyond its interval.

**Free check first, from the files:** are the chains at .50, .60, .70 and .80 nested, i.e. is one list enough for every cap? Nesting is a condition of the optimality claim. It has not been measured.

**After each outcome:**
- **(b) holds:** write it as a statement to prove (proposition, assumptions: exact re-coding, damage monotone in the chain and independent of earlier timing, nested chains; proof sketch from s5 §2). Repeat A against B1024 once on Falcon counters. Contribution 1 is then: one price gives one joint chain over state heads and the K/V of KV heads, and lazy execution of it is proven optimal under stated conditions. PM-KVQ and Downshift are special cases without the proof and without the state.
- **(c) holds:** derive a price for when to cut from the measured path term and test it against A.
- **Flat in the shift:** step 438's exposure reading is withdrawn; the gain is granularity alone. Tell the user.

This is a test of a cause, not of a gain, so no M and U are given for it. For any price of when to cut that follows (c), U is unknown until this test runs.

## 4. What not to do now, and which decisions were wrong

**Not to do now:**
- **Dyadic or nested KV code (s5 G1).** The whole KV cost on counters is +2.0 [0.6, 3.4] lines. At most 22–32 % of the squared error comes from re-coding (s5 synthetic). So U ≈ 0.3 × 2.0 = 0.6 lines (upper end ≈ 1.0), against M = 1.9. That lever is closed.
- **Contribution 2 state codes:** carry kernels, sink removal (s2 G1), compressing the buffer (s2 G3). On Qwen, lowering the state costs no answers; on Falcon, published stochastic rounding already closes the gap (U under 1.9). This should be told to the user as closed under these conditions, not searched further.
- **Follow-ups of step 437.** Its verdict is STOP, and its repair would be a published write rule.
- **Length prices (s1 G1, s3 G2).** The user bars them.
- **The tail score on the model's own rollouts (s3 G3).** It is still closeness.
- **Online read scores (s4).** They are weak, and the order of cuts is flat.

**Owed items:**
- 93 (the plain published arm) and 49 (PM-KVQ's sensitivity plus integer program) must come before any claim table, not before step 439.
- 25, 35, 44 and 97 have lost their reason: the order is flat, the state codes are closed, the objective work is parked.

**Wrong decisions:**
- The 14:15 reading ("no lever of contribution 1 or 2 with U ≥ M left") was right. Steps 436 and 437 then went on inside that bound anyway.
- The 16:23 reading "exposure stands" claims a mechanism that step 438 cannot separate from lateness.
- s5 calls its G2 "support, not contribution". For this goal that is wrong: whether timing needs a decision at all is the core question of contribution 1.

## 5. The question asked

**The fundamental gap:**
- PM-KVQ (2505.18610), Downshift (2612.18060), ElasticKV (2609.33536) and ARKV (2603.08727) all lower KV when memory fills.
- None shows that this timing is optimal, or when it stops being so.
- None treats a state that is rewritten at every step.
- None compares lowering on demand with a schedule at equal peak memory.

**The hypothesis** is (b). **The method** is the priced joint chain, executed lazily, with a proof.

**Nearest published work:**
- Lazy KLL (1907.00236): the same argument, but for dropping items rather than narrowing them.
- *Read What Matters* (2610.11245): nested codes, but storage fixed at 8 bit and chosen at read time.
- PM-KVQ: lowers on demand, with no optimality result.

The novelty is modest and should be told that way.

The strongest existing method on file, PM-KVQ on a GGA+PW state, is already in our comparison. Downshift is not: it picks across requests for KV only, and the user limited the baselines to three (12-28 00:38).

**For the user:** If lowering as late as memory forces turns out to be provably best, and no score of a unit beats the published one, will you accept that proof together with the joint chain as contribution 1?

Sources: [PM-KVQ](https://arxiv.org/pdf/2505.18610), [Read What Matters](https://arxiv.org/pdf/2610.11245), [ARKV](https://arxiv.org/pdf/2603.08727v1), [Quantize What Counts](https://arxiv.org/html/2502.15075v3), [CONF-KV](https://arxiv.org/pdf/2605.24786), [2606.08635](https://arxiv.org/html/2606.08635v1)

Requirements:
- 2027-01-02 15:57 "관련 연구 찾아서 근본적인 gap, hypothesis, solution, method 찾는게 유일한 진행상황임": met by the chain in sections 2, 3 and 5, resting on s1–s5 and a live search.
- 2027-01-02 15:40 "근본적인 원인이나 해결책을 찾는 방향이 아니잖아": step 439 tests a cause (exposure against path dependence), not the room left.
- 2027-01-02 02:10 "v 내리는 거 하지마셈 … 방법적인 개선으로": the test stays inside the set widths, caps and tasks.
- 2027-01-02 04:24 "KL 말고 다른 방향으로 가능한지": answered by the finding that the *when* decision, not a new closeness score, is what is open.
- 2026-12-26 02:57 "출력이 늘어날수록 KV와 state를 동적으로 조절": the test decides whether the score must depend on token count.
- 2026-12-27 17:48 "어떻게 점진적으로 낮추느냐가 이 연구의 기여": the method is how the joint chain is lowered over time.
- 2026-12-26 02:44 / 12-28 05:15 (ending is not the criterion): the readout is recall slips and lines right, with no ending measure.
- 2026-12-29 23:41 (no token positions): the units stay state heads and the K/V of KV heads.
- 2026-12-30 20:29 (contributions 1–3): contribution 2 is reported as closed under these conditions, with its bound.
- 2026-12-31 02:27 (general across hybrids): a repeat on Falcon follows if (b) holds.
- 2026-12-28 00:38 (three baselines only): Downshift is not added.
