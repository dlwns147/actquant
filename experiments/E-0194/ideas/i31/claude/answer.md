**1. What the user wants, and what the results show**

The user wants a principled score and search of our own for lowering KV and state together during generation at a fixed memory (12-27 17:48, 12-30 20:29). It must hold across hybrid models (12-31). It must not be built from accuracy (12-28 21:44) or from whether the text ends (12-26 02:44). The aim is "더 나은 점수, 방법" (a better score and method), not a claim of contribution (12-29 17:00). The user has already said that today's lead "comes from existing methods using memory badly" (12-28 15:50).

What the results establish:
- **The lead at .50 is reach.** When it ends, PM-KVQ's integer program has no solution at .50, so every layer ends at 2 bit (r4819), and the rivals keep the state fixed. Inside the 5-bit rival's own length limit, our queue leads by −0.2 at 4K and +0.8 at 8K. Its whole lead is the longer reach before memory runs out (r4972; p184).
- **Texts that end are 95–100 % right in every arm.** So the main tasks score only one thing: does a text end inside its budget.

What the facts leave out:
- **At .60 the memory no longer limits the result.** The .70 rows are not above the .60 rows: 4K 71.5 against 75.2, 8K 65.5 against 66.8 (r5088, r5090, r5126). No text of ours stops at full memory at .60.
- **The task split flips.** At 8K .60, against the 5-bit form, our queue is ahead on puzzles and behind on maths (r4723, r4939).

**2. The cause, and its rivals**

- **Reach (best supported).** The queue can lower the state, so it reaches the length wall later. This predicts no lead inside the rival's reach and none once memory stops binding. Both hold.
- **Better choice of cuts.** This predicts a lead inside the reach and at .60. That is not shown anywhere, except over the 4-bit form.
- **Compression lengthens texts at .60.** This predicts that the uncompressed model ends clearly more texts than our queue at .60. It is unmeasured.
- **The ceiling is the items themselves.** The items were picked near the target length, so this predicts that the uncompressed model also runs past it and the misses stay. It is also unmeasured.

The finer parts of the rule (head price, exact exchange rate) show nothing because there is nothing to win inside the reach. That is 0–2 points (room50), while 400 rows can only detect about 4–6.

The one-sided exchange-rate result (KV price ×4 loses) fits reach. Pushing the state lower leaves 4.6 more texts unfinished, so it is a finishing effect (step 390), not a score quality.

**3. What follows: measure the ceiling before building anything**

Gap rule: M = 3 points, the bar used throughout.

- **Inside-reach choice at .50:** U ≈ 2 at 4K and 8K (facts; room50). That is below M, so this lever is closed there.
- **Floor bytes (making the lowest setting cheaper):** at 2 bit, the queue and scales are 2,112 B of a head's 7,488 B. Over 768 heads that is 1.62 MB, or about 351 tokens of 2-bit KV at 4.6 KB a token.
  - The .50 to .60 gap is 2,930 tokens at 8K (13.5 MB) and 1,505 at 4K. Texts that end beyond the .50 wall carry 8.1 and 9.2 points.
  - Linear share: U ≈ 351/2,930 × 8.1 = 1.0 at 8K and 351/1,505 × 9.2 = 2.1 at 4K. Both are below M.
  - This should be confirmed on CPU from the end lengths of the .60 rows already on file.
- **At .60:** U is unknown. The cheapest measurement of it comes first.

**The one test: a ceiling at .60, 8K and 16K, on the same 200 items × 2 seeds, sampler and seeds**
- **U0:** W4 weights, bf16 KV, fp32 state, no cap.
- **U1:** W4, KIVI g128 KV at 4 bit, 8-bit state with PW, nothing lowered, no cap.
- **Og at .60:** already on file (r5126; 16K from step 384/389).
- Report accuracy, tokens to `</think>`, the share ended, and failure types.

What each outcome means:
- **Kill:** U0 − Og, pooled over 8K and 16K, has an upper end below 3. Then no score, search or state code can earn answers at .60 on these tasks. Qwen's main tasks are then closed for method work, and the room only reach could reach at .50 has been bounded above. Score testing moves to Falcon-H1R-7B puzzles: uncompressed minus PM-KVQ@4 is +7.6 [−0.7, 16.1] there, and the user wants generality across hybrids.
- **U0 − Og ≥ 3 with the interval above 0, and U1 ≈ U0:** the cuts cost it while memory is spare. The price misses what a cut does in free generation (stated in the facts as unknown). That term is derived next, without labels.
- **U1 ≈ Og:** the starting codes cost it. The 8-bit state code becomes the lever (contribution 2).

**4. What not to do now**

- No more variants of the decision rule on Qwen main tasks (rates, head prices, crossovers): U is below M.
- No Falcon head-score forks: they need about 10 draws an item, and our head price is retired.
- No floor tweaks (key rows, PW slots): U is about 1–2, and the user doubted pruning (12-30 05:43).
- No GGA+PW fixed split (01-01 00:58).

Owed items:
- **Must come before any .60/.70 claim against PM-KVQ, but not before the ceiling:** 43, 49 and 52 (the public code's pairing changes all 200 rival plans).
- **Have lost their reason:** 2 (fill has left the method); 22, 25, 30 and 61 (head order answered by steps 383 and 388); 44.

Wrong earlier decisions:
- The uncompressed row was parked as "waiting for the user" while dozens of finer arms ran, arms whose room only it bounds.
- From 12-31 05:48 on, the stored-path price was carried to other hybrids on teacher-forced KL, after KL had already ordered plans against answers (E-0190 r23; r5109).

**5. The question as asked**

It assumes a loss exists inside the reach. The records say it is under 2 points at 4K and 8K. The right question is where (cap, task, model) a loss exists that allocation can touch, sized by a ceiling first.

Nearest published work:
- **[2611.38968](https://arxiv.org/pdf/2611.38968):** joint KV and state quantization, but uniform and static. It scores 0 % here at .50.
- **[PM-KVQ](https://arxiv.org/pdf/2505.18610):** progressive KV with a fixed state. Its form on a 5-bit GGA+PW state is the strongest rival on file and is in our table.
- **[ARKV](https://arxiv.org/pdf/2603.08727v1):** runtime budget, KV only.
- **[DASC](https://arxiv.org/pdf/2608.30386):** selects state units, no lowering of precision.

None of them lowers state precision during generation. So the setting is open, but its measured value is reach.

The question for the user: may one uncompressed W4 row and one "start widths, nothing lowered" row run on the 8K and 16K items, as a ceiling only, not as a baseline?

Requirements:
- 2026-12-28 00:38 "지금 다른 연구 3개 베이스라인 말고 다른거는 측정하지마셈" (measure nothing but the three published baselines): the ceiling rows are asked for first, not run.
- 2026-12-28 15:50 "지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임" (today's margin comes from the rivals using memory badly): the lead is told as reach and not claimed.
- 2026-12-29 17:00 "기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지" (the aim is a better score or method, not a contribution): room is measured before a score is built.
- 2026-12-26 02:44 "출력을 끝내지 못한다 자체로 어떤 score 나 탐색 방법을 만드는 건 좀 휴리스틱" (a score built from not ending is heuristic): no length score is proposed; length is only measured.
- 2026-12-23 "acc 만 보는게 아니라 generated tokens, logits 등" (not accuracy alone, but tokens, logits and the rest): tokens, ending and failure types are reported.
- 2026-12-29 17:0x "55%는 왜재는 거? 50%가 잇는데" (why .55 when .50 exists): only the settled caps are used.
- 2026-12-31 02:27 "하이브리드 모델들에 일반적으로 통용되는 방법" (a method that holds for hybrids in general): Falcon-H1R is the next place if Qwen is closed.
- 2027-01-01 00:58 "GGA+PW + KV 고정 배분 는 재지 마셈" (do not measure GGA+PW + fixed KV split): it is not an arm.
- 2026-12-30 20:29 the three contributions: contribution 2 is tested by U1.

Sources:
- [Joint KV-Cache and Recurrent-State Quantization (2611.38968)](https://arxiv.org/pdf/2611.38968)
- [ARKV (2603.08727)](https://arxiv.org/pdf/2603.08727v1)
- [DASC (2608.30386)](https://arxiv.org/pdf/2608.30386)
- [Hybrid Associative Memories (2603.22325)](https://arxiv.org/html/2603.22325)
- [How Do Recurrent and Attention Layers Divide Labor (2612.01267)](https://arxiv.org/pdf/2612.01267)
