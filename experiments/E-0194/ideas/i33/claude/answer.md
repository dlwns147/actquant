**Recommendation: settle whether plain once-in-9 rounding by itself makes puzzles end later, with one clean paired run on the main tasks. Don't claim once-in-9 as our own state code. Any further work on the state code beyond it is closed on the counters.**

**1. What the user wants, and what the results show**

- **Goal.** At a fixed memory, lower KV and state step by step as the text grows. The contribution is how that is decided, plus a state quantizer fit for falling widths (12-30). The method must hold across hybrid models (12-31).
- **Ruled out:**
  - heuristics, and scores built on "the text does not end" (12-26, 12-28);
  - extra forgetting, unless it is shown to help long outputs in general and its costs are weighed (12-29);
  - forced cuts as a measure of quality;
  - state above 8 bit + PW;
  - token position as a unit;
  - published parts mixed together and called ours (12-28).
- **What is established:**
  - On the counters, all of the method's lowering costs about nothing (+0.42 [-1.20, 1.95]).
  - The loss is there at the start. Coding the 8-bit state at every write costs 3.50 [1.77, 5.27] lines against once in 9 writes at the same bytes (r5190).
  - Exact KV adds only 1.52, which is not shown.
  - After once in 9, only 0.70 [-1.41, 2.77] is left against coding nothing.
  - The method's lead over its rivals comes from delay: cutting KV one unit at a time, only when needed. This holds on Qwen (+2.68) and on Falcon-H1R (+4.30).
  - Which units are cut adds nothing (-0.16, +0.86). Our KV ranking was withdrawn against PM-KVQ's plain layer order (r5165).
- **What is not explained:** the later puzzle endings under once in 9 (-10.1 [-16.7, -3.8] at 8K .60, r3918). That row changed four things at once: the write correction, the 2-bit dither, the prompt's state coded every 128 tokens, and the prompt KV coded. It has never been run again with the plain code or the repaired prompt pass. The facts sheet doesn't say that the earlier decision withdrawing the test rested on exactly these mixed rows.

**2. Cause of the later endings: three explanations**

- **H1, the bundle.** The write constants were fitted to every-write rounding, and the dither and prompt coding came along with them. *Predicts:* plain once in 9 ends puzzles within ±3 points of every-write and still gains on content.
- **H2, rounding acts as forgetting.** Every-write rounding at low widths wipes out small entries, which works like extra decay. Once in 9 removes that. Support: 162 heads written at 3 bit from the start gained +14.8, of which puzzles +10.6 (r3541). *Predicts:* puzzles still lose under plain once in 9; the delay begins only after cuts below 4 bit and grows with the share of such heads.
- **H3, the published direction.** Nearest rounding stalls forgetting (2612.29580), so once in 9 should forget more. *Predicts:* puzzles end sooner.

H1 is the best supported. In the clean counter run, once in 9 wrote more lines (88.6 against 82.1) with fewer recall slips, which is progress, not a stall. But it is untested on the main tasks.

**3. What follows, and the one test**

- **Step 0, no GPU.** From r3918's saved texts, find where the once-in-9 puzzle texts fall behind in tokens: before the first cut, or only after heads drop below 4 bit. Before the first cut points to H1 or the 8-bit code; after points to H2.
- **The test.**
  - Arms: the method as it is (Og: every write, plain nearest code, PW, prompt exact, repaired prompt pass) against Og9. Og9 differs only in the write rule: 8 slots fill, then everything is folded in and the matrix is coded once, at the same charged bytes and with the same prices.
  - Cells: 8K .60 and 4K .50 (where the old losses were), 200 items × 2 seeds, natural endings.
  - Read maths and puzzles apart, inside groups by the original model's length. Also read thinking length and the log-prob of the end-of-thinking token.
  - About 3 GPU-h. Og's rows on file are reused only where they come from the same driver and seeds. Owed 81 (Og at 60 slots) must be settled before then.
- **Kill rule:** if puzzles Og9 − Og ≤ −3 with the upper end below 0 in either cell, H1 is dead.
- **After each outcome:**
  - **Killed:** once in 9 does not become the default. Next, measure per head on given texts how much old content each write rule keeps, at 8/4/3/2 bit. The trade-off is then judged as the user asked on 12-29.
  - **Not killed, and maths or overall ≥ 0:** once in 9 becomes the state code of every arm. Before anything is called equal memory, owed 2 must be done: the engine must free the old queue, so that peak memory is measured.
- **M and U:** M = 1.9 lines on the counters, or 3 points on the main tasks.
  - U for any state code better than once in 9, on the counters: the 0.70 left after it (r5190), plus the 0.42 that all the lowering costs (r5181), about 1.1. That is below M, so this lever is closed there. It can come back only on a task where coding nothing gains more than once in 9 does.
  - U on the main tasks is unknown, because there is no uncompressed row. Per gap.md, the test above is the smallest one that decides it.

**4. What not to do now**

- More rounding variants (stochastic, read-shaped, dither, a predictor of which rounding fits): U is below M, and step 394 already killed stochastic rounding of stalled entries.
- More head-order or KV-price contests.
- A search over bits and slots together: no content gain (r4072).
- The .70 / .80 tables, or more hybrids, before the write rule is settled.

**Earlier decisions that were wrong:**

- The 02:07 withdrawal of the once-in-9 answers test. It rested on the confounded rows r4075, r3913 and r3918.
- The branch of that decision that closed contribution 2 on "nearest + PW".

**Owed items whose reason is gone:** 22, 25, 30, 75 and 77 (the head order is retired). Items 43, 49, 52 and 58 come before the rival table, not before this test.

**5. The question asked, and published work**

- **Cause:** coding the whole matrix again at every token.
- **Nearest published work:**
  - **PACE** (2610.29545, opened): rounds the state only once every few tokens from a buffer, per-column scales, the slowest heads at 8 bit. Its widths are assigned in advance, not lowered during generation.
  - **LeapQuant** (2609.38166): re-quantizes every 16 tokens. FP8 coded at every step gives 14.6 % on AIME against 87.9 % for FP32, which matches our finding.
  - ReplaySSM and DeltaLog also keep pending updates and rewrite the state seldom.
- **So once in 9 is not ours.** Under gap.md it becomes the baseline. The rivals must then carry it too, otherwise our lead mixes in the write rule.
- **What is left that is ours:**
  - Measured: in a cap-driven joint queue, the write rule is the dominant state loss, larger than every cut together. This holds on both model families.
  - The open part: whether a lowered head should be folded before it is cut. Our own KL rows show once in 9 helps much less at low widths (KL ratio .062 at 4 bit, .671 at 2 bit). That claim stands only if a cut priced with this difference changes the answers.
  - Hardware: folding cuts state write time from 29.66 to 10.65 ms a step.

**For the user:** if once in 9 passes, may the three settled baselines be run once more with the same once-in-9 write rule, since it is a published state code?

**Requirements:**
- 12-30 20:29 "1. … score 및 탐색 방법 2. state dynamic … 양자화 방법": contribution 2 is judged by M/U, and once in 9 is credited to PACE.
- 12-19 23:3x "하드웨어 친화적이어야 됨": once in 9 makes the state write 2.8× faster, and measured peak is owed.
- 12-29 15:2x "망각이 일반적으로 효과가 있으면 … trade off도": H2 is tested, not used.
- 12-26 01:41 "출력을 길게 한다에 집중이 된 해결방법 …": ending is read as a symptom inside the test, never as the score.
- 12-26 18:33 / 22:37 "원본 모델이 … 길이를 … 나누고" and "강제로 끊는게 의미가 있냐": natural endings, read in groups by the original's length.
- 12-28 08:18 "결정한 세팅만 … 베이스라인들은": rivals with the new write rule go to the user as a question.
- 12-27 02:4x "8비트 pw를 상한으로": every arm starts at 8 bit + PW.
- 12-26 20:31 "기존의 방법을 받아들일거면 … 확장하는 형태로": PACE is the base; what is ours is stated separately.
- 12-23 "generated tokens, logits 등 … 참고": lengths and end-of-thinking log-probs are read.
