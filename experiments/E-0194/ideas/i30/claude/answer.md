## What to do next in E-0194, after the head price lost to GGA+PW in answers

**1. What the user wants, and what the results show.** The user wants a principled score and search that lower the KV cache and the state together during generation at a fixed memory. The contribution is *how* the next unit to lower is chosen (12-27 17:48, 12-28 06:13), and it must hold on hybrids in general. They ruled out:
- scores built from "the text does not end", and credit for added forgetting;
- head groups, token positions, and baseline variants;
- GGA+PW with a fixed KV split;
- treating "we beat the gradient" as the goal: "if the gradient does not fail, use it".

What step 383 establishes: GGA+PW's Eq. 8 head cost (Og), used inside our queue, beats our stored-path price (Op) by 3.75 [0.9, 6.6] pooled. The whole loss is in texts that do not end (+4.4 not ended). Where both arms end, they are equally right (97.5 / 97.5). The gap opens between about 10,000 and 11,320 tokens.

The facts sheet leaves out that three earlier answer readings already pointed the same way:
- Qwen counters: GGA's order minus ours, +0.41 (r4334);
- Falcon-H1R puzzles: ours minus GGA's, −5.5 [−13.8, 2.8] (r4369);
- Falcon-H1R forks: +0.5 (r4985).

Our price was credited only in KL on given texts. Even that KL win (fact 4) was measured with the state rounded once in 9 writes, not with the plain every-write code that Op actually runs.

**2. The cause.** Three explanations compete:
- **(a) Slow heads stall under nearest rounding.** Op leaves 121 slow heads at 3 bit or less near the end; Og leaves 42. With nearest rounding at every write, small updates are lost, so these heads cannot forget and the text runs on. 2612.29580 shows the same effect: keeping the slowest 10 % of heads exact removes 88 % of budget overruns. Our price does not see it. Step 380 predicted no difference at 3 and 2 bit on Qwen, but nearest measured 25.9× and 12.9× the KL of stochastic rounding: a first-order price has no ceiling for a head that runs away. Eq. 8 weights each head by its long-horizon writeback adjoint, so it happens to keep slow heads high.
  - Predicts: the loss is tied in time to the slow-head cuts; texts ended by 10,000 tokens are level (true).
- **(b) Early layers.** Op puts twice as many 2-bit head-tokens in layers 0–4 (394 vs 189 thousand at 8K). This predicts harm from early in the text, but the arms are level up to 10,000 tokens.
- **(c) Redraw noise.** This predicts nothing time-locked. The pooled interval excludes 0, but 16K alone (−1.2) does not.

(a) is the best supported. It explains the answers; it does not justify a score built on ending.

**3. What follows.** The state-head score becomes GGA+PW Eq. 8 as published, with its own calibration. Our stored-path price leaves the method, including its use in timing the state cuts. Otherwise the method would order heads by one price and time the cuts by another.

What is left as ours is the single damage-per-freed-byte queue over both memories, run while the text grows. Its value is not yet shown. In step 308 the exchange rate between state and KV was flat over a factor of 16 on counters, and the lead over PM-KVQ at .50 is mostly longer reach.

**The one test: does the cross-memory exchange earn anything?**
- **Arms:**
  - **Jg:** one queue. A state unit's cost is Eq. 8's predicted loss increase for one width step. A KV unit's cost is our existing KV price, which matched measured single-cut KL (rank .99, r4383). Both are in nats per generated token, with no fitted constant. Lower the least cost per freed byte.
  - **Jg×4 and Jg×¼:** all KV costs multiplied by 4 or ¼.
  - **Og:** on file.
- **Settings:** plain code (nearest, PW, rounding at every write), cap .50, 8K and 16K, 200 items × 2 seeds, and the same length limit for every arm.
- **M = 3 points** (the frozen bar).
- **U:** the only bound on file is room50 (r4976): arms with a fifth more memory gain at most +5.2 at 8K and +6.8 at 16K inside the 5-bit form's length limit. Reach beyond that limit is not bounded, so by `gap.md` U is unknown and this test is itself the smallest deciding measurement.
- **Outcomes:**
  - Jg not below Og (lower end above −3) **and** both rescaled arms lose at least 3 with intervals below 0: the exchange is the lever and is our contribution. Next: equal measured peak (owed 2), then Falcon-H1R.
  - Jg level but the rescaled arms flat: nothing in the decision rule is ours on these tasks. That goes to the user.
  - Jg below Og by 3 or more: our price carries the *timing* of state cuts against KV. Its role is the exchange rate, tested next on Falcon-H1R.
- **Before the runs (no GPU):** on the step 383 texts, use tokens and log-probabilities to check whether Op's unended texts start repeating after slow-head cuts. This tests (a) against (b).

**4. What not to do now.**
- No new head-price forms: coherent folds give the same order as Og (fact 3).
- No head-order answers on Falcon-H1R: about 22 seeds a side would be needed (r4377).
- No state-quantizer work: it is closed (fact 7).
- No forgetting arms.
- No crossover runs on GPU (second half of owed 69). Whichever plan difference carries the gap, Eq. 8 is already the score; the cause stays a file analysis.

Owed items that have lost their reason: 22, 25, 30, 44 and 61. Items that must come before any claim, though not before this test: 2, 43, 49, 52.

**The earlier decision that was wrong:** crediting the head price by KL on given texts (steps 331, 334, 374, 12-31 07:13 onward) while answers disagreed, and with a different state code from the one run in answers.

**5. What was asked.** The price lost because it cannot see stalls that build up in free generation. Eq. 8's adjoint weighting protects exactly those heads. The state score is now Eq. 8. What remains as ours is the cross-memory queue, and the test above decides whether it counts.

On published work:
- **Nearest:** [2611.38968](https://arxiv.org/pdf/2611.38968) splits memory by a static grid with one width per memory. [ARKV](https://arxiv.org/html/2603.08727v1) and [RDKV](https://arxiv.org/pdf/2605.08317) cover only the KV cache. A search found nothing that changes state and KV precision together during generation.
- **Strongest rival on file:** PM-KVQ on a 5-bit GGA+PW state is in the comparison. Og leads it by +7.0 [0.5, 13.5] inside its length limit at 16K.

**A question for you:** if the exchange rate proves flat, may the contribution be stated as the cross-memory queue built from published parts, or must the search go on for a new decision rule?

Requirements:
- 2026-12-26 02:41 "gradient 가 … 가장 간단하고 효과적": the gradient (Eq. 8) did not fail in answers, so it is used.
- 2026-12-26 03:20 "기울기 점수 자체를 이긴다가 목표가 아니라": our price is retired without regret.
- 2026-12-26 20:31 "단순히 받아들이는게 아니라 … 확장": Eq. 8 is the base; our part is the exchange, shown or not by the test.
- 2026-12-28 06:13 "어떤 기준을 가지고 state 와 kv를 낮출지": the test measures exactly that criterion.
- 2026-12-28 15:50 "기존 방법들이 utilization 을 잘못하는 거임": the lead over the rivals is not used as evidence; the rescaled arms are.
- 2026-12-26 02:44 "출력을 끝내지 못한다 자체로 … 휴리스틱": stalling only explains; the score has no ending term.
- 2026-12-29 15:1x "망각을 잘해서 … 분배랑은 상관 없고": no forgetting arm.
- 2026-12-23 "배분을 바꿔가면서 시험하는 건 필요할떄만": the arms change only the exchange, for a stated reason; the cause is checked on files.
- 2026-12-23 "acc 만 보는게 아니라": the pre-check uses tokens and log-probabilities.
- 2027-01-01 00:58 "GGA+PW + KV 고정 배분 는 재지 마셈": not among the arms.
- 2026-12-28 06:2x ".50 먼저": the cap is .50.
- 2026-12-31 02:27 "하이브리드 모델들에 일반적으로": Falcon-H1R comes next after a pass.
