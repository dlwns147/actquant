# What to do next in E-0194: nothing inside contributions 1 or 2 can earn 3 points in this setting

## 1. What the user wants, and what the results show

**What the user wants.** Their latest words set the goal. Under a fixed memory, KV and state are lowered step by step as the output grows. The progress that counts is a better score or search (contribution 1), or a better state quantizer for falling widths (contribution 2), inside the setting as it is (01-02 02:10, 02:12).

**What the user ruled out:**
- making the setting wider (V below 2 bit, lower widths, a shared pool);
- added forgetting, and any score built on "the text does not end";
- grouping units, token positions, forced endings;
- using accuracy inside the score;
- steps the researcher designs alone.

**What the results establish:**
- **The lead is reach.** At equal measured peak (.50), the method beats PM-KVQ on a 5-bit GGA+PW state by +5.53 [1.72, 9.52] over three tasks, one model, because its texts get further (r5372).
- **The lost answers are unfinished texts.** Texts that end are 95–100 % right in every arm (facts 12-28).
- **State precision buys nothing.** Keeping the state at 8 bit, above the cap, with the same KV cuts and wall gives −2.50 [−5.50, 0.50] on maths + puzzles, −0.48 on KOR logic and −0.25 on counters (step 432).
- **Cut order buys almost nothing.** A perfect item-by-item choice among four cut orders gives +0.75 [0.12, 1.50] (step 427).
- **The closeness scores misorder plans.** KL, D and the gradient price put plans in a different order than their answers do (step 423).

**What is left unexplained.** Whether KV precision inside the wall still holds content. The ceilings on file have upper ends just above 3: +0.12 [−3.00, 3.25] (facts item 2, different slots) and +1.06 [−1.44, 3.59] (step 422).

## 2. The cause

| Account | Predicts | Status |
|---|---|---|
| (a) The bytes at the floor bind | State at 8 bit gains 0; the ideal version inside the wall gains about 0; only freed floor bytes gain, in proportion to the tokens they buy | Fits all three measurements |
| (b) The state code loses content | State at 8 bit gains 3 or more | Refuted (step 432) |
| (c) The score orders cuts wrongly | The order oracle gains 3 or more | Refuted (+0.75) |
| (d) KV precision inside the wall loses content | The matched ceiling gains 3 or more | Not strictly excluded |

(a) is best supported. At .50, all 64 KV units and 617–674 of 768 heads sit at 2 bit at the wall. Any policy that reaches that floor stops at the same token. A score or search can therefore only change content inside the wall, and the ideal version of that is worth about 0 to 1 point.

## 3. What follows, and the arithmetic

- **Contribution 1 (score, search).** The best reading of the ideal version inside the wall (U) is 0.12 to 1.06 points. The smallest gain that would matter (M) is 3. U < M, so the lever is closed in this setting, not the problem.
- **Contribution 2 (state code).** Step 432 is an ideal-precision state that costs nothing in bytes, and it gains nothing. U is about 0 < M, so this lever is closed too.
- **Reach through the state code's own bytes.** Step 424 measured 1,419,264 B → 308 tokens → 1.84–2.22 points, about 1.3–1.6 points per MB per text, nearly all at 4K.
  - 3 points needs at least about 2.1 MB per text, and returns fall with distance.
  - The floor overhead is 768 × 2,112 B = 1.62 MB of write queue. PW is required in every arm (user, 12-28 08:28), so it is not released.
  - State scales are 768 × 1,280 B = 0.98 MB. Halving them frees about 0.49 MB, worth about 0.7 points.
  - KV scales belong to KIVI's format, which is shared with the rivals.
  - U ≈ 0.7 < M.
- **Shorter correct texts.** Excluded by the user.

**The one test, to make "none" strict.** A matched ceiling:
- Arm Z: exact state and KV at 4 bit, never cut. Each text stops at the method's own wall token.
- Against: the method (Og).
- Same slots (100), seeds and 4 draws. 8K maths + puzzles and KOR logic at .50. About the size of step 432.
- It is a bound only, never reported as performance.

**Kill:** upper end below 3 on both tasks. Then contributions 1 and 2 are closed here and the user is told.
**If Z − Og ≥ 3 with the interval above 0:** content is lost inside the wall through KV precision (the state has already been excluded). The KV price, judged in answers, becomes the only open lever for contribution 1.

## 4. What not to do now, and which decision was wrong

- **Not to do now:**
  - the FP32 carry arms B and C;
  - the update-preserving rounding rule (decided 01-02 03:52);
  - once-in-9 variants, stochastic rounding and dither;
  - any new closeness score (KL, JSD, gradient);
  - more cut-order tests;
  - the 2611.38968 and PM-KVQ rows at .70 / .80.
- **Owed items whose reason is gone:** 25, 35, 44 and 97; 58, and the .70 / .80 part of 49 (the user stopped those caps); 93 (steps 396 and 383 answered it).
- **Owed items that still apply:** 83 is needed only if counters run again. Item 49's PM-KVQ form must be named beside every claim against PM-KVQ.
- **Wrong decision:** the state-code repairs judged in KL (steps 410, 417, 418, 429–431) were run before the simple test "leave the state at 8 bit". The 12-28 facts already said that finished texts are right in every arm. Step 432 should have come first.
- The decision of 01-02 12:55 was right.

## 5. What was asked in particular

No, there is none. By the arithmetic above, nothing in contribution 1 or 2 can earn 3 points inside the user's setting. The matched ceiling decides the one open case, (d).

**What may be claimed and told to the user:**
1. **A finding (a contribution-3 point).** When widths fall only as memory fills, state precision above the floor is worth no answers on maths, puzzles, KOR logic or counters. The state's bytes are worth reach instead.
   - This runs against the published default in 2611.38968, which cuts KV first and keeps state bits.
   - It also runs against the "full-precision running state" practice (2612.07603).
   - Limits: Qwen3.5-4B only, cap .50, and the state was lowered late (72 of 77 slow heads stay at 8 bit until token 6,656).
2. **The joint queue's lead at equal measured peak** (+5.53 over three tasks). It comes from reach, which the user already calls the rivals' poor use of memory, not a method of ours.
3. **Negative results, with their cause now measured:** the cut order, closeness scores and state-code repairs do not move answers, because precision is not what binds.

**Nearest work.** 2611.38968 found that KV and state losses nearly add up and kept state bits; it never tested whether state precision is worth anything once widths fall. 2612.29580 (prior k1) puts an upper bound under 1 point on late narrowing, which agrees with us. The strongest method on file, PM-KVQ with its layer sensitivity and integer program, is in the comparison (step 368). A web search found nothing that trades state precision against KV reach under a hard cap. SGLang's elastic Mamba/KV pool shares bytes across requests, which the user put off.

**Question for the user:** Do you accept "state precision is in surplus; the gain is reach" as the result in this setting, or do you want to choose a setting where precision binds?

Requirements:
- 01-02 02:10 "성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지" — no wider setting is proposed; the lever arithmetic stays inside the current widths, caps and tasks.
- 01-02 02:12 "내가 말한 기여에서 진행이 잇지 않는 이상 진행이 없는 거나 마찬가지임" — the reach lead is reported as no progress on contributions 1 and 2.
- 01-02 02:05 "안되는 근본적인 원인이 뭔데?" — the cause is given as a mechanism (the bytes at the floor bind) with measured numbers and a test that can refute it.
- 12-28 08:28 "PW는 모든 state quant 에 넣는게 아니냐고" — releasing the write queue at the wall is not used.
- 12-28 15:50 "성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임" — the +5.53 is told as reach, not as our method.
- 12-29 15:1x / 12-26 02:44 (forgetting and ending are not credited) — shorter texts are excluded as a lever.
- 12-26 22:3x (forced endings are no measure) — the ceiling arm is a bound only, stopped at the method's own wall.
- 01-02 02:13 "너혼자 하니까 계속 이상한데 빠지는 거잖아" — the one test goes to the other models before it is built.

Sources:
- [Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs (arXiv 2611.38968)](https://arxiv.org/pdf/2611.38968)
- [Hybrid models meet SGLang (PyTorch blog)](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/)
