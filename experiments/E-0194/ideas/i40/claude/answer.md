**1. What the user wants, what is ruled out, what the results show**

The user wants a score and search, and a state quantizer, that make dynamic KV + state mixed precision work better at a fixed memory, judged in answers (12-30, 01-01 18:59). It must hold on other hybrid models too (12-31).

Ruled out: added forgetting, scores built on "the text does not end", token positions or eviction, several texts sharing one memory ("나중에"), the .70 and .80 caps, a KV start other than 4 bit, a state above 8 bit, and any state arm without PW.

What the results establish:
- **At .60, nothing is left to win.** W4 alone minus the method is −0.75 [−3.83, 2.25] (step 408). The upper end is below the bar of 3.
- **At .50, the loss is reach.** Texts that end inside the wall come out nothing lowered minus the method +0.83 [−1.96, 3.67] (step 407). Ended texts are 95–100 % right in every arm.
- **On main tasks, the starting codes cost nothing that shows:** +0.42 (step 408).
- **Every change to orders and prices has tied.** The three rules are level (step 406). Our head price lost to GGA's (step 383). Step 410's code correction failed in every arm.
- **KOR logic at .50 is left out of the facts as the one open cell.** Nothing lowered minus the method is +2.88 [−0.24, 6.01], all of it in texts ending (92.8 vs 86.1 %). Whether that is reach or texts that the cuts lengthened has not been measured.

**2. What stands in the way**

Three explanations compete:

- **(A) The floor.** The wall is where every unit is already at its lowest width. Its place depends on bytes, not on choices.
  - Arithmetic from the bytes in facts §6: floor = state 768 × 7,488 B + window 4,194,304 B = 9.95 MB. At .50 that leaves room for 3,749 / 7,618 / 15,355 tokens at 4K / 8K / 16K, about 0.93 of the target.
  - Prediction: the cuts do not lengthen texts, and only a smaller floor helps.
- **(B) Cuts lengthen texts.** Prediction: nothing lowered ends inside the wall more often than the method.
- **(C) The price misweighs units.** Prediction: order changes move answers.

On the main cells (A) holds. (B) gives +0.83 there, and (C) is refuted by steps 383, 404 and 406. Cuts are nearly free because they come late: damage builds to only .18–.36 of its late rate in the first 64–256 tokens after a cut.

**Answer to the question:**
- A score cannot move the wall.
- A state code with the same bytes cannot move it either. The floor bytes are fixed by the menu and by the PW queue the user requires.
- So on maths and puzzles there is no room at either cap.
- The only open cells are KOR logic at .50 (U ≤ 6.0) and the counters. On the counters, after the published once-in-9 rule, Qwen shows +0.70 [−1.41, 2.77] and Falcon +1.43 [−0.20, 3.23]. Both points are under the 1.9 bar.

**3. The one test to run first (free, no GPU)**

Split KOR logic at .50 by whether each text ends inside its own wall, in the same way step 407 did (room407-style), from the saved step 409 texts.
- Arms: nothing lowered, the method, and PM-KVQ on GGA+PW at 5 and 6 bit.
- M = 3 points.
- U = the measured difference "nothing lowered minus method, ended inside the wall". The ceiling on file is 6.01 (read409_kp.txt).

What to do after each outcome:
- **Upper end below 3:** there is no room anywhere inside the settled setting. Put the question below to the user.
- **3 or more, with the interval above 0:** on KOR the cuts lengthen texts. Next, the step 399 split of state steps against KV steps on KOR, and only then a price that sees lengthening.

**The one change of setting for the user:** add one state width below 2 bit (1 bit, PW kept).
- Halving a 2-bit head's codes (7,488 − 2,112 = 5,376 B) frees 768 × 2,688 B = 2.06 MB. That is 448 tokens of 2-bit KV.
- The gaps between the .50 wall and the target are 347 / 574 / 1,029 tokens. Texts ending in those gaps are worth 9.2 / 8.1 / 5.1 points (facts).
- If the 1-bit heads cost nothing, U ≈ 9.2 / 6.3 / 2.2, which is above M at 4K and 8K.
- This is the only setting where both contributions can show. Which heads may go to 1 bit, and when, is a score question (contribution 1). A 1-bit state code that survives is a quantizer question (contribution 2).
- 1-bit KV (CQ, below) would move the wall further. But the user fixed KV at 2/3/4, and KV-only work is not the claim.

**4. Not to be done now**

- **Step 410 follow-ups and owed 90:** their premise failed.
- **Owed 25 and owed 44:** the cost of a cut is bounded at +0.83 inside the wall, so they have lost their reason.
- **The 2×2 of starting codes on the main tasks** (second in the 19:11 decision): step 408 gives +0.42, so it has lost its reason.
- **Owed 58:** the user stopped .80.
- **No new orders, prices, units, roundings or once-in-9 variants** on maths and puzzles.
- **Must come before any table against rivals is told, but not before this split:** owed 2 (equal measured peak) and owed 43, 49 and 52 (faithful rival code).

**Earlier decisions that were wrong:**
- **Taking step 410 first (19:11).** Steps 407 and 408 had already bounded the room in answers, and the 02:07 decision had already said a code only moves length. A test in KL alone could not show in answers.
- **Choosing .50 on 12-28 because methods "separate more".** That separation is reach, and the user called it the rivals' poor use of memory (12-28 15:50).

**5. Against published work**

- **Nearest:** 2611.38968 (uniform joint widths with a 16-bit residual), PM-KVQ and Downshift. None of them has a state below 2 bit or falling state widths.
- **Strongest rival for the goal:** PM-KVQ on a GGA+PW state. It is in our comparison, and our lead over it at 5 and 6 bit on KOR is not shown (+2.9, +2.4).
- **Sub-2-bit state:** none on file. PACE is INT4 and GGA+PW goes down to INT2. Sub-2-bit KV exists: [Coupled Quantization, arXiv:2405.03917](https://arxiv.org/abs/2405.03917), NeurIPS 2024.

**Question for the user:** "May the state menu add one width below 2 bit (1 bit, with PW), so the .50 wall can move and a score or state code can show in answers?"

Requirements:
- 2027-01-01 18:59 "근본적인 원인 해결책에 대흔 프로세스" — met: cause (the floor bytes), where a solution could show, and the deciding test.
- 2027-01-01 17:38 "80%까지는 당장 재지 말고, 점수 부분에서 gap 이 없나?" — met: no .70/.80; the score gap is bounded by arithmetic.
- 2027-01-01 18:03 "아직도 태스크는 수학 퍼즐이 다인가?" — met: the first test is on KOR logic.
- 2026-12-27 03:23 "우리 kv 탐색공간은 2 3 4" — kept; KV width is not proposed for change.
- 2026-12-09 "state 는아직 잘몰라서 얼마나 할지 모르겠는데" / "state 저비트도 더 찾아봐" — basis for asking about a 1-bit state width.
- 2026-12-28 08:28 "PW는 모든 state quant 에 넣는게 아니냐고" — PW is kept in the 1-bit width.
- 2026-12-28 07:49 "더 낮출수 없으면 끝내야 하지않나" — the wall ends the text, unchanged.
- 2026-12-28 10:46 "나중에 확장할 일이지" — a shared memory pool is not proposed.
- 2026-12-29 23:41 "토큰 단위는 지금 규려할게 아니라니까" — no eviction or token positions.
- 2026-12-29 15:1x "망각을 잘해서 정확도를 올리는건 … 분배랑은 상관 없고" — no forgetting; reach gains are not credited to the score.
- 2026-12-30 20:29 "1. … score 및 탐색 방법 2. … 효과적인 양자화 방법" — U is given for both.
- 2026-12-31 02:27 "하이브리드 모델들에 일반적으로 통용되는 방법" — Falcon numbers are kept in the bounds.
