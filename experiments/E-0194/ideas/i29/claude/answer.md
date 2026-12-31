## 1. What the user wants, and what the results show

The user wants a principled rule of our own that decides which state head or KV head is lowered next, and when, as memory fills. The goal is not a contribution to claim but a better score or method, measured to be better (12-28 06:13, 12-29 17:00). The user ruled out several things:
- a lead that comes from rivals using memory badly (12-28 15:50);
- scores built on whether a text ends;
- forgetting;
- token positions;
- grouping heads;
- hand-made orders as candidates.

What the results establish:
- Texts that end are 95–100 % right in every arm. All of the lost accuracy is texts still running when memory is full.
- At .50, our cuts on the rivals' plain state code (Op) beat the 5-bit form only by reaching further. Inside that rival's length limit the difference is −0.2 at 4K and +0.8 at 8K.
- At .60 there is no lead over the 5-bit form.
- Inside the 5-bit form's .50 length limit, arms with a fifth more memory are hardly better: at most +3.0 at 4K, +5.2 at 8K and +6.8 at 16K.
- Our own state code adds +0.44 [−2.31, 3.12] in answers. X − Op holds 0 in all four cells.

What the facts leave out: the main table has never had a queue that uses the same floor without our score. The longer reach comes from being allowed to lower the state at all (facts line 7), and any order of cuts would get that. So the step 376 "credited to ALLOCATION" result does not separate the score from the floor.

## 2. Why nothing can be credited to the score yet

There are three rival explanations:
- **(a) The tasks saturate.** Ended texts are right whatever the plan, so only reach counts. This predicts that a random queue with the same floor matches Op inside the rival's reach.
- **(b) The order matters, but published prices already give it.** Our price and the published gradient cost rank units almost alike (rank correlation .97–.99). This predicts Op ≈ a queue ordered by the published prices, and both above a random queue.
- **(c) Our price adds something.** This predicts Op is above both.

(a) is best supported at 4K, where more memory gains nothing inside the rival's reach. At 16K, X at .50 is +6.8 [1.8, 11.8] over the 5-bit form inside its reach, so (b) and (c) are only possible at 8K and 16K.

## 3. The one test: Op against queues that use no score of ours

**Setting:**
- Qwen3.5-4B, W4, the settled main items (200 × 2 seeds), cap .50, at 8K and 16K. 4K is left out because its ceiling (U ≈ 3) is no more than M.
- Plain state code (nearest rounding, PW, rounded at every write), the same menu and floor, the same cap ledger. Lowering happens only when memory is full.

**Arms:**
- **Op:** our price, one queue over state heads and KV heads (on file at 8K; 16K is running).
- **Og:** the same queue, ordered by the published prices: GGA Eq. 8 cost for state heads and PM-KVQ's gradient-L1 sensitivity for KV heads. Each is divided by its own mean, as PM-KVQ's code does, so the exchange rate between state and KV is not ours.
- **Or:** the same queue in a random unit order, with a fixed seed per text.
- **Counters:** the same three arms on the 100 interleaved-counter texts at .50, where allocation alone already beat the rivals.

**Readout:** right answers inside the 5-bit form's .50 length limit (reach376.py), pooled over 8K and 16K (800 paired rows), plus right lines on the counters.

**M = 3 points**, the bar used throughout (point at least 3, interval above 0).

**U:** room50.py measures a ceiling of about 5 points at 8K and 7 at 16K. It is the gain of a .60 arm (20 % more memory than any .50 order) over the 5-bit form inside that form's reach. This is an upper bound only because no uncompressed row exists on these items.

**What kills it:** if the upper end of Op − Or is below 3, the choice of units earns nothing on these tasks. Contribution 1 in accuracy then reduces to "the state may be lowered too", which the user has said is not the contribution (12-27 15:40).

**After each outcome:**
- **Op − Or ≥ 3 with the interval above 0, and Op − Og ≥ 3:** the score earns its place. Next come equal measured peak (owed 2), faithful rivals (owed 43, 49, 52, 58), then other hybrids.
- **Op − Or ≥ 3 but Op ≈ Og:** the order matters, but the published prices are enough. The only part left that could be ours is the exchange rate between state and KV. Test that next: KV prices × 4 and ÷ 4 at 16K.
- **Op ≈ Or:** no order can be judged by accuracy in this setting. That goes to the user (question below).

**Owed items:**
- **Before the test:** owed 66 (reading the reach split of the running 16K Op cell, which costs nothing) and owed 61, which this test is.
- **Before any claim against rivals, but not before this test:** owed 2, 43, 49, 52 and 58.
- **No longer have a reason:** owed 1 and 5 (the fill write rule left the method at step 376); owed 45, 53, 63 and 65 (the rounding claim is dropped, see below).
- **Still needed:** owed 22, reading QBitDelta and FisherQuant, before any price is called ours.

## 4. What not to do now, and which decision was wrong

- **No more rounding work for contribution 2.** Step 380 passes its frozen rule, but always-nearest is right in 11 of 11 of the same cells. Owed 65 set "more cells than always-nearest" as the pass condition, so this should be read as the "rule fails" branch of 01-01 02:07. The state code stays nearest + PW, and contribution 2 is closed under these conditions. Falcon-H1R's stochastic-rounding gain (KL .534) is already published ([2611.01864](https://arxiv.org/abs/2611.01864), [2612.29580](https://arxiv.org/abs/2612.29580)). Only let the coupled-fork pilot that is already running finish.
- **No more seeds against PM-KVQ, no 4K score tests, no read-shaped rounding in answers.** Ended texts are right whatever the code is.
- **The wrong decision:** step 376, and the 12-31 13:18 line, credited the .50 lead to the score's "allocation". The rivals had a different floor, and no arm with the same floor but no score was run.

## 5. The specific questions, and prior work

**Contribution 1:** the next step is the test above. It is the only test that can separate our criterion from the floor.

**Contribution 2:** it does not deserve more work after its narrow pass.

**Prior work:** the nearest published methods are already on file:
- [2611.38968](https://arxiv.org/pdf/2611.38968): uniform joint grid; it collapses here.
- PM-KVQ on a GGA+PW state: the strongest rival, and in the table.
- [ARKV](https://arxiv.org/html/2603.08727v1) and Downshift: KV only, no recurrent state.
- [Run Exact, Rest Compressed](https://arxiv.org/pdf/2612.07603): never lowers the running state.

None of them orders cuts over state heads and KV heads together, so the strongest method is already in our comparison. A fresh search found nothing newer that does.

**Question for the user:** may an uncompressed row be run on the 8K and 16K main items? It is the only number that fixes the ceiling of any score on these tasks.

Requirements:
- 2026-12-28 06:13 "어떤 기준을 가지고 state 와 kv를 낮출지를 결정할 수 있는게 우리 기여점": the test isolates the criterion against a random queue and a queue ordered by the published prices, all with the same floor.
- 2026-12-28 15:50 "기존 방법들이 utilization 을 잘못하는 거임": no lead over the rivals is credited; the comparison stays inside our own floor.
- 2026-12-29 17:00 "더 나은 점수, 방법, 해결책을 찾는게 목표": M = 3 sets a kill number on the measured gain.
- 2026-12-26 01:41 and 2026-12-29 15:1x (ending and length are not the axis): no arm or score uses ending; the readout is taken inside the rival's reach.
- 2026-12-27 00:5x and 2026-12-28 03:55 (no heuristic orders as candidates): the random order is a control only.
- 2026-12-29 23:41 (no token positions) and 2026-12-27 19:33 (no grouping): units stay single heads.
- 2026-12-28 06:2x and 2026-12-29 17:0x (caps .50 / .60): the test uses .50 only.
- 2027-01-01 00:58 "GGA+PW + KV 고정 배분 는 재지 마셈": that arm is not included.
- 2026-12-30 20:29 (three contributions): contribution 2 is stopped under these conditions, with the reason given.
- 2026-12-31 02:27 (generality): other hybrids come after a pass.
- 2026-12-31 05:06 "왜 아직도 점수에 기존 방법보다 더나은 방법을 못찾는 거지?": answered by the missing same-floor control and the Og arm.
