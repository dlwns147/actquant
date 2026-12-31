# E-0194, step i24: what to do next

## 1. What the user wants, and what the results show

**What the user wants.** A principled score and search that decide which state head and which KV unit are lowered next, and how far, as the output grows under a fixed memory (12-27 17:48, 12-30 20:29). It must hold for hybrid models in general (12-31 02:27). The contribution cannot be the lead over rivals that use memory badly (12-28 15:50). Each finding must change the score or the search, and that change must then be tested (12-29 17:00).

**What the user ruled out:**
- forced endings as a measure;
- scores built on "the text does not end";
- token positions;
- grouping units;
- added forgetting unless it is shown to be general;
- accuracy inside the score;
- comparing allocations without a causal reason.

**What the results establish:**
- **The stored-path price (SP) is right for single state heads.** It ranks single-cut measured KL at .996 on Falcon-H1R-7B and .995 on Nemotron, against .94–.97 for GGA's cost. Its level is right except at 2 bit (the 2-bit sum is 21× too high, from a few dear heads).
- **SP lowers queue KL against GGA's head cost on three models:** H1R .709, Nemotron 4K .78, Qwen puzzles 1.32 / 1.11 in our favour. It does not on Qwen counters (1.00) or Tiny-R (1.10, from one off-calibration text).
- **No answer shows the head choice:**
  - Qwen counters: W − G is +0.41 [−0.50, 1.32].
  - H1R puzzles: SP − G2 is −5.5 [−13.8, 2.8].

**What the facts leave out:**
- On H1R puzzles, G2 (77.1) is above the uncompressed model (70.6). No head score can show room there.
- The SP and G2 texts part at token 1,221 (median), but their plans first differ at 5,894. The answer difference is sampling redraw, not the plan.
- 98.7 % of the KL saving comes after token 4,096, where few texts are still deciding.
- On Qwen counters there is a gap that is real and large: uncompressed − G is +5.9 [3.2, 8.7]. It does not come from which heads go down.
- KV carries about 2/3 of the queue KL on Qwen, and the KV price has never been compared with measured single-unit KL.

## 2. What stands in the way

Three explanations compete:

- **(a) KL is the wrong verdict.** Lower-KL plans do not answer better (as in 2611.28318). This predicts that the lower-KL arm ties or loses even with sampling noise removed.
- **(b) The head-choice effect is real but small and late.** In absolute nats it is far below the sampling redraw and the rest of the loss. This predicts that, with the noise removed, answers only differ after the first different cut, and the difference is small.
- **(c) The lever is somewhere else.** The remaining loss sits in the KV cuts, or in the floor of the lowest setting, not in the state-head order. This predicts that a perfect KV part (or a perfect state part) returns most of the 5.9 points.

(b) is best supported: KL agrees with answers wherever both were read (the Qwen counters tie in both). (c) is untested and is the only one with measured room.

## 3. The one test to run first

**Attribution by ideal parts on Qwen3.5-4B counters.** Use the same 100 texts of 720 lines as step 330, at .50 and one sample.

**Arms:**
1. **G:** on file, 48.0 right lines.
2. **G-Sx:** G's KV schedule, state kept at 8 bit + PW throughout.
3. **G-Kx:** G's state schedule, KV kept at 4 bit throughout.

Arms 2 and 3 break the memory limit on purpose: they are the "ideal version" of one part, as `gap.md` asks.

**Fixed settings:**
- Same KV cuts, state cuts and schedule as G wherever an arm keeps them.
- Sampler: common random numbers, i.e. a per-item, per-position seeded draw with batch-invariant arithmetic. Check first: two uncompressed runs must give identical texts.

**M and U:**
- M = 1.5 lines, the bar already used in step 330.
- U = 5.9 (from `readw330.txt`: 53.9 − 48.0). No part can return more than the uncompressed model gives.

**Outcomes and what follows:**
- **G-Kx − G ≥ 3, interval above 0:** the lever is KV. Next:
  1. Measure the KV price unit by unit (owed 28): 64 units × {4→3, 3→2, 4→2}, single cuts, FP32, against measured KL.
  2. If the rank is below about .95, or the level is off by more than 2×, repair the KV price the way the state price was repaired: the error the store really holds, summed before squaring.
- **G-Sx − G ≥ 3:** the lever is the state width mix or the codec at the lowest widths. Next: the 2-bit price level (21× too high) and the per-model basis (Nemotron .44 KL; Qwen worse).
- **Both below 1.5:** no single part returns the gap. Allocation is at its ceiling on this task at .50, and what remains is the floor of the lowest setting. Then a state quantization method that lowers the bytes of the lowest setting (contribution 2) is the work.

Cost: under 3 GPU-h.

## 4. What not to do now

- **More seeds of SP against G2 on H1R puzzles:** U < 0 there, because G2 is above the uncompressed model.
- **The joint queue against PM-KVQ with more seeds:**
  - The charter's proposal rule excludes more seeds.
  - The user has said that lead is rivals using memory badly.
- **New price forms:** moving the gradient along the path is closed on both models.
- **Rotating the basis for all heads:** it does not hold across models (Qwen is 2–6× worse).

**Which owed items come first:**
- **Before this test:** only the common-random-numbers check.
- **Before any equal-memory claim** (not before this test): measured peak, items 2, 12 and 13.
- **Before SP is called ours:** item 22, reading FisherQuant and QBitDelta. FisherQuant (opened) prices weights only. Its form applied to the state was worse (FQ / J 1.73).
- **Lost its reason:**
  - Item 32: H1R puzzles are closed for head choice.
  - Item 30: answered, texts part at 1,221 and plans at 5,894.
- **Wait for a fill result:** items 1 and 8.

**Which earlier decision was wrong.** The 10:00 decision sent H1R answers once SP / G2 ≤ .90. It treated a KL ratio as enough without checking for room: G2 was already level with the uncompressed model. It also ran under a sampler that redraws texts long before the plans differ.

## 5. What was asked in particular

The two options offered are the wrong next step. Comparing more seeds against PM-KVQ cannot find our own score's value. Measuring the KV price cut by cut is right, but only after the attribution shows that KV holds the gap.

**Nearest published work:**
- GGA+PW's Eq. 8 head cost (2610.39931): on file and already in the comparison.
- FisherQuant (2612.33476): weights only, no state, no KV.
- PM-KVQ (2505.18610): its KV sensitivity is first order and has never been checked against measured single-unit KL.

The strongest existing method for the goal, PM-KVQ on a GGA+PW state, is already in the comparison.

**Question for the user:** if neither part returns the 5.9 points, may the main work move from the allocation order to a state quantization method that lowers the bytes of the lowest setting?

Requirements:
- 2026-12-27 17:48 "같이 점진적으로 낮출떄 어떻게 점진적으로 낮추느냐가 이 연구의 기여잖아": the test finds which part of the queue the next decision rule must change.
- 2026-12-28 15:50 "성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임": the PM-KVQ rerun is declined.
- 2026-12-29 17:00 "더 나은 점수, 방법, 해결책을 찾는게 목표": each outcome leads to a change of the score or the codec that is then tested.
- 2026-12-23 "배분을 바꿔가면서 시험하는 건 필요할떄만": the arms are ideal parts for a causal question, with the reason written first.
- 2026-12-26 22:37 "기준 없이 그냥 강제로 끊는게 의미가 있냐는 말임": texts end naturally; no forced ends.
- 2026-12-30 16:51 "왜 수학에만 집중하지?": counters, not maths.
- 2026-12-31 02:27 "하이브리드 모델들에 일반적으로 통용되는 방법": a KV price repair would be checked on Nemotron and H1R next.
- 2026-12-30 20:29 "state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법": this is the branch taken if neither part returns the gap.

Sources: [arXiv:2612.33476 (FisherQuant)](https://arxiv.org/abs/2612.33476)
