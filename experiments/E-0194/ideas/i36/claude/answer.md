**1. What the user wants, and what the results show**

The user's goal, as of 12-24, 12-26 and 12-30: at a fixed memory, lower the KV cache and the recurrent state step by step as the output grows. They expect three contributions: a score and search of our own, a state quantizer that suits falling widths, and other points particular to this goal. The method must hold on hybrids in general (12-31). The user has ruled out:
- heuristics;
- scores built from "the text does not end";
- credit to the allocation for ending sooner (12-29);
- grouping units and token positions;
- the GGA+PW + fixed-KV arm (01-01);
- Gemini.

The user also says a lead over rivals that only comes from rivals using memory badly is not a contribution of ours (12-28 15:50).

What the results establish:
- **Which unit is cut earns nothing.** Our state-head price lost to GGA's order (−0.92 on Falcon). Our KV order against PM-KVQ's plain order was withdrawn (+1.25 [−1.4, 3.9]).
- **There is no room for any score over these widths on the counters task.** Nothing lowered minus the method is +0.67 [−0.46, 1.90] on Falcon and +1.0 [−0.2, 2.3] on Qwen.
- **Cutting KV one unit at a time, only when the next token does not fit, is a real gain.** It is +2.7 on Qwen and +4.3 on Falcon.
- **The falling state pays on Qwen's main tasks:** +10 to +26 over every fixed width (step 401). On those cells, right answers equal texts that ended.
- **The content loss is in the starting codes.** On Falcon the state code costs +3.13 and the KV code +2.00 (step 402). Only the state part is shown in lines both arms wrote (+1.95 [0.54, 3.36]).

What the facts leave out:
- The reach forecast missed in both directions: 3 of 8 cells held. At 8K with a fixed 4-bit state, +3.2 was forecast and +19.8 measured.
- Equal-byte state plans are already known to change text length by up to 1,393 tokens.
- Coding the state once in 9 writes made maths texts end later (−3.0 pooled) without any extra wrong answers.

**2. The cause in the way**

On the main tasks, why does a fixed state lose to the falling one?
- **H1, reach only.** A fixed state takes bytes, so fewer tokens fit. This predicts gaps close to the reach forecast and equal lengths on items that both arms finish.
- **H2, length inflation.** A low-width state held from the first tokens stalls forgetting, as published in 2612.29580 and 2611.12127. The texts grow longer and hit the wall. This predicts that fixed low-width arms write more tokens than the method on items both finish, and more the lower the width.
- **H3, wrong content.** This is excluded, because finished texts are 95–100 % right in every arm.

H2 fits best. The 8K cells with a fixed 4- or 5-bit state run far above the reach forecast, and the once-in-9 result shows the state code moves length by itself. The Falcon content loss is a separate cause: coherent rounding bias building up through the recursion. Giving the same error a random sign leaves only .025 of the KL, and stochastic rounding leaves .031. Step 403 is already testing that cause in answers.

**3. The ONE test to run first, while step 403 runs: no GPU, on the saved step-401 texts**

- **Arms:** method Og against each fixed state (GGA+PW mean 4, 5, 6 bit and plain 8 bit), at 4K and 8K.
- **Items:** those finished by both arms of a pair. This selection favours the fixed arm being short, so a ratio above 1 is conservative.
- **Measure:** the paired tokens to the end, as the ratio fixed / Og with a bootstrap 95 % interval over items.
- **Second measure:** scale Og's token positions by that ratio and redo the reach forecast, frozen before it is read.
- **Kill for H2:** at 8K with a fixed 4-bit state, the ratio's interval includes 1.00, or the corrected forecast still misses the measured gap (outside its interval) in 3 or more of the 8 cells.
- **If H2 holds,** the method's claim is about *when* the state falls. A low state early costs length as well as noise, so the state should stay high while the memory allows. The price then needs a term for that lengthening, derived from the stall mechanism (lost decay at low width), not from ending labels. Whether the user accepts such a term is their call (question below).
- **If H2 is killed,** the falling state is reach only. The claim shrinks to "KV on demand, and state in the same queue when 2-bit KV cannot reach the end". It then needs a byte rule that predicts which cells need the fall, tested on fresh cells.
- **M and U for this lever:** M = 3 points. U is at most the measured gap beyond the reach forecast: +16.6 at 8K with 4 bit, and below 0 in 2 of 8 cells, from step 401 in `results.jsonl` line 682. So there is room in some cells and none in others. The first reading decides which.

For Falcon: if step 403 puts stochastic rounding ≥ 1.9 above the plain code, contribution 2 becomes "the rounding of the state's matrix code chosen by family". Qwen's KL ratios (1.14–26, stochastic worse than nearest) say it will not carry over as it is.

**4. What not to do now**

- No new head or KV prices, and no more order tests: there is no room (step 400).
- No once-in-9 adoption.
- No new rounding predictor: it was closed.
- Owed items whose reason is gone: 22 (the stored-path price is retired), and 25, 26, 30 (head-level room).
- Owed items that must come before any table is told as a win: 2 (equal *measured* peak), 43 / 49 / 52 / 85 (PM-KVQ with its published integer program), and 82.

The wrong earlier decision is step 401's frozen reach rule. It assumed lengths do not depend on the state plan, which the record already contradicted (1,393 tokens). The 14:08 branch "a fixed width ties on Qwen too" also expected one answer across tasks. The tasks split instead: the fall is needed on maths and puzzles, and ties on counters.

**5. What the method claims now, and published work**

Backed by the measurements, the method claims:
- at a fixed memory, lower one unit only when the next token does not fit;
- let the state fall in the same queue, which pays where reach binds;
- the unit order is the published one.

It does not yet claim a score of its own.

The nearest published rivals:
- [2611.38968](https://arxiv.org/pdf/2611.38968) uses one uniform joint width per budget, with no change during generation. A new search found nothing newer on lowering state precision during generation ([LeapQuant](https://arxiv.org/pdf/2609.38166) keeps one fixed period).
- Downshift (2612.18060) demotes KV at runtime when memory runs short. It is the closest published form of our only replicated gain, the delay, and it is not in our comparison.
- The strongest rival on file, PM-KVQ, is in the comparison, but not yet in its faithful form (owed 49, 52).

Two questions for the user:
- Does a gain that shows up as texts finishing within the memory count as the allocation's gain, when it comes from lowering the state later rather than from forgetting added on purpose?
- May Downshift be added as a baseline, since our one replicated gain is its idea?

Requirements:
- 12-27 17:48 "같이 점진적으로 낮출떄 어떻게 점진적으로 낮추느냐가 이 연구의 기여잖아" ("how KV and state are lowered gradually together is this research's contribution"): the test decides whether *when* the state falls is the claim.
- 12-28 15:50 "성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임" ("the size of our gain comes from existing methods using the memory badly"): the gains over rivals are not claimed; only our own mechanism is tested.
- 12-29 15:1x "망각을 잘해서 정확도를 올리는건 원본에도 해당하는 거라 분배랑은 상관 없고" ("gains from forgetting apply to the original too, so they have nothing to do with allocation"): no added forgetting; length is read only as damage from a low-width state, and the question goes to the user.
- 12-26 02:44 "출력을 끝내지 못한다 자체로 어떤 score 나 탐색 방법을 만드는 건 좀 휴리스틱할 수 잇음" ("building a score or search from 'the output does not finish' can be heuristic"): any length term has to be derived from the stall mechanism, not fitted on endings.
- 12-28 00:38 "다른 연구 3개 베이스라인 말고 다른거는 측정하지마셈" ("measure nothing beyond the three published baselines"): Downshift is asked about, not run.
- 12-31 02:27 "하이브리드 모델들에 일반적으로 통용되는 방법" ("a method that holds for hybrid models in general"): Falcon's step 403 and Qwen's KL ratios decide whether the state code can be claimed across families.
- 12-23 "acc 만 보는게 아니라 generated tokens, logits 등" ("not accuracy alone, but generated tokens, logits and the rest"): the test reads the generated token counts.
- 01-01 11:29 "제미나이 사용 중지" ("stop using Gemini"): nothing here uses it.
