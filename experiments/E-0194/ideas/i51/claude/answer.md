# What comes next in E-0194: the state's rounding rule while widths fall (contribution 2)

**Short answer:** at 8 bit the method's own state code loses nothing to repair. At 6, 4, 3 and 2 bit nobody has measured it. The first step is a cheap replay that settles whether the method itself swallows the net change at those widths. If it does, the rounding rule to test is "stochastic only where nearest rounding would swallow the change" (called DZR below), tested in answers against plain stochastic rounding.

**1. What the user wants, and what the results show**

The user set the goal of 12-30: an effective quantizer for a state whose widths fall during generation. It must fit inside the settled setting (widths, caps, tasks). It must come from a root cause, use no hand-set values, be hardware-friendly and hold across hybrids. Gains from forgetting or earlier endings are not credited, and widening the setting is ruled out (01-02).

- **W1 (the method's every-write code) at 8 bit, nothing lowered:** level with the exact state. 66.0 against 67.4 right, length ×1.014.
- **W9 (once in 9):** lower KL, lower retention (ρ) and about a tenth of W1's read error. Yet it loses 4.5 points there, and 6.75 points under falling widths on new seeds (it repeats). The loss comes through texts that do not end.
- **R1:** −17.4 points, length ×1.097.
- **Left out of the facts:** step 430's own per-step fit already orders all three rules. The net change kept, r+s, is W1 +.003, W9 −.0012 and R1 −.0044. Their lengths are 1.014, 1.033, 1.097 and their right shares 66.0, 62.9, 50.0. This is only three points, read after the fact.
- **Room:** inside the method's .50 wall, W4 alone minus the method is +1.78 [−1.17, 4.72] (step 422), and nothing lowered minus the method is +0.83 [−1.96, 3.67] (step 407). At .60 there is no room: −1.3 [−4.3, 1.6].

**2. The cause**

- **(a) Retention undone (ρ):** predicts W9 beats W1. Refuted.
- **(b) Size of the error:** predicts W9 is best. Refuted.
- **(c) Dead zone of nearest rounding:** the net change of a step, removal d plus write B, is smaller than half a grid step and is dropped.
  - In slow heads, d and B of the same token nearly cancel (cosine .93). R1 and W9 round that small net and lose it.
  - W1 pairs today's d with the write from 8 tokens ago (cosine .15), so each step changes a lot and rounds fairly.
  - (c) fits the order of all three rules. It also predicts that the grid step grows about 4×, 17×, 36× and 85× from 8 bit down to 6, 4, 3 and 2 bit. Then W1's pairing no longer lifts the change above half a step, and W1 itself starts to swallow it.
  - Records agree: swallowed entries carry .2–.3 of the rounding error at 8/6 bit and .5–.7 at 4/3 bit (step 410 d). The mean write loss also rises with falling width.
- **(d) Rival:** only the closing channel or the model's own words fed back. Not separated.

(c) is best supported, though weakly.

**3. What follows**

**Rule (DZR).** At each write, for each matrix entry:
- x = the exact new value on the current published column grid, m = the stored value.
- If nearest(x) equals nearest(m), round x up with probability equal to its fractional part, using a counter hash of (layer, head, row, column, token).
- Otherwise round to nearest.

It adds no bytes and has no constants: the half step is the grid's own dead zone. Its extra operations and measured tok/s are reported beside the plain code, as the hardware condition (G-97) requires.

How it differs from the nearest methods:
- **Plain stochastic rounding:** adds noise to every entry.
- **BDR (2610.15709):** always forces a full step toward the sign of the write alone.
- **Concrete case:** d = −.75 s, B = +.80 s, net = +.05 s (s = grid step).
  - Nearest loses .05 s every step.
  - BDR moves a full +s.
  - DZR moves +s with probability .05, so it loses nothing on average.

**The first test (step 431):** a replay on the 72 texts of step 430, no answers, about 1–2 GPU-h.
- **Widths:** fixed 6, 4, 3, 2 bit, plus the real schedule of cuts at .50 (Og).
- **Arms:**
  - W1 nearest (the method)
  - W1 + DZR
  - W1 + full stochastic rounding
  - W1 with an fp32 carry of the lost remainder (ideal, bytes not charged)
- **Readout:** r+s and ρ in the slow tenth of heads.
- **Kill:** if W1 nearest's r+s stays at or above −.0012 at every width the method holds, the method does not swallow the change. That line is W9's value, which costs 3–4.5 points. Then no rule follows from this cause, and the user is told so.
- **Pass:** W1 nearest falls to −.0012 or below, and DZR brings it back to 0 or above.

**Then the answers test:**
- **Arms:** Og, Og + carry (ideal, measures U), Og + DZR, Og + stochastic rounding.
- **Cells:** .50; maths and puzzles at 4K and 8K (200 × 4 draws) and KOR logic, paired draws.
- **Main readout:** right at the target length, three tasks weighted equally. Beside it: length against the exact state, and right among texts both arms end.
- **M = 3 points. U:** 1.78 from file, upper end 4.72, so not resolved; the carry arm settles it.
- **Decisions:**
  - Carry − Og upper end below 3: this mechanism is closed.
  - DZR − Og at least 3 with the interval above 0: DZR joins the method.
  - DZR − stochastic rounding ≤ 0: the published rule is the code, with no claim of ours.
- **What each account forecasts:** the dead-zone account expects DZR to bring lengths back toward the exact state and gain about +1 to +2. The KL account (step 394: ×1.21) expects it to lose.
- **Generality:** if it passes, the same replay runs on Falcon-H1R. The dead zone does not need a delta rule.

**4. What is not to be done now**

- More W1-against-W9 draws: W9 has repeated its loss. R1 with a width conversion: −17.4.
- The step 430 follow-up on waiting vectors (A) in answers: A has the same r+s as W1, so the cause predicts no gain.
- **Wrong decision:** judging state codes by KL bars. This covers steps 394, 410, 412, 417 and 418, and the 01-01 closure "always nearest, 11 of 11". KL put W9 at .30–.42 of W1 while W9's answers fell 4.5–6.75 points.
- **Owed items:** none must come first.
  - 93 and 97 concern scores.
  - 83 applies only if counters are added.
  - 25, 49 and 58 have lost their reason: the user stopped .70 and .80.

**5. The question asked**

- **Is the loss in the method itself?** At 8 bit, no. At 6–2 bit, not measured; step 431 decides.
- **W1 against W9:** the question says step 430 does not order them. It does, by r+s (the net change kept), not by ρ.
- **Prior work:**
  - Stalling under nearest rounding, fixed by stochastic rounding, is published for 16-bit states (2612.29580, 2611.12127, 2611.01864), as are Weyl dither (2609.39185) and BDR (2610.15709).
  - Stochastic rounding is reportedly the production practice for Mamba states in the Nemotron 3 Super report. That claim comes from a search snippet; I did not open the report.
  - None of these covers 2–6 bit under falling widths, or gating by the net change of a step.
  - Stochastic rounding is the strongest existing method. It was never run in answers on Qwen because KL rejected it, which is a bad reason. That is why it is an arm.
- **For the user:** if plain stochastic rounding wins, may the rival arms carry it too (question 4)?

Sources: [2611.38968](https://arxiv.org/pdf/2611.38968), [2610.15139](https://arxiv.org/pdf/2610.15139), [2609.39185](https://arxiv.org/pdf/2609.39185), [2611.01864](https://arxiv.org/pdf/2611.01864), [2611.12127](https://arxiv.org/pdf/2611.12127)

Requirements:
- 2026-12-30 20:29 "state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법": the test is of the state code under falling widths.
- 2027-01-02 02:05 "안되는 근본적인 원인이 뭔데?": the cause comes with its coefficients (r+s) and a number that kills it.
- 2027-01-02 02:10 "v 내리는 거 하지마셈 … 방법적인 개선": same widths, caps and tasks; no widening.
- 2026-12-19 23:3x "같은 비트에서 … 하드웨어 친화적이어야 됨": zero extra bytes, a hash, tok/s reported.
- 2026-12-26 20:31 "기존의 방법을 받아들일거면 … 우리의 기여점을 확실하게": stochastic rounding is the base and the rival; the gate is ours.
- 2026-12-29 15:1x "망각을 잘해서 정확도를 올리는건 … 분배랑은 상관 없고": no added forgetting; length is judged against the exact state; content is reported apart.
- 2026-12-23 "acc 만 보는게 아니라 generated tokens, logits": lengths and the replay's signed errors are read, not right answers alone.
- 2026-12-31 02:27 "하이브리드 모델들에 일반적으로 통용되는": a Falcon-H1R replay follows.
- 2027-01-01 17:38 "80%까지는 당장 재지 말고": the tests run at .50 only.
- 2027-01-01 18:03 KOR logic "저번에 설정하지 않았나": KOR logic is in the answers test.
- 2026-12-27 02:4x "8비트 pw를 상한": the state starts at 8 bit with PW.
