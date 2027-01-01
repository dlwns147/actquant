**1. What the user wants, and what the results show**

The goal was restated on 12-27 and 12-28. It is a criterion of our own that decides *how* the state and the KV cache are lowered together as the text grows under a fixed memory limit. It must be a real method, not a mix of published parts. Three contributions are aimed at: a score and search, a state quantization method for falling widths, and points that set our goal apart. The method must hold for hybrid models in general.

The user ruled out:
- heuristics and hand-set constants
- added forgetting, and any score built from "the text does not end"
- forced endings
- token positions, grouping, eviction, and a memory pool shared by texts
- accuracy inside the score
- swapping allocations with no causal question behind it

They also said the present lead comes from rivals using the memory badly, so it is not a contribution.

The results establish four things:
- **Only texts cut short lose points.** Texts that end are 95 to 100 % right in every arm, so at .50 all of the loss is texts stopped by full memory (32 to 44 % of them).
- **Which units are cut, and in what order, costs almost nothing.** All the cuts together cost at most +1.0 lines on the counters on Qwen and +0.67 on Falcon. Within the wall, a better choice of cuts can win 0 to 2 points.
- **Letting the state fall is needed, but only for reach.** The queue beats the best fixed state by +10.0, all of it from longer reach (inside the fixed arm's own limit: +0.56).
- **The three order rules are level** (60.7 / 60.5 / 60.8). The joint price has no measured edge over "all KV cuts first, then the state".

The researcher's facts leave two things out:
- **Step 376:** our whole state code (dither, read-shaped rounding, write correction) against the rivals' plain code is +0.44 [-2.31, 3.12]. So there is no state-code contribution on the main cells either.
- **E-0190 r16:** read-shaped rounding at static 7 MB widths brought tokens back to the exact model's length (-1,353 tokens) and gave +5.8 [3.5, 8.2].

Still unexplained: rounding the state once in 9 writes helps content on the counters (+3.5) and lowers KL about 2.5 times, yet on maths the texts end later (-6.0). E-0187's Q9 did the same.

**2. What still stands in the way**

The remaining loss is the length wall. Two explanations compete:
- **(A) Our coding makes the texts longer.** The starting codes (8-bit state coded at every write, KV at 4 bit) lengthen the texts past the wall. This predicts that an exact state and KV, with nothing lowered, end clearly more texts within the .50 wall's token count.
- **(B) The texts are long anyway.** They are long for the exact model too, so only bytes move the wall. This predicts that exact minus coded ending share is about 0.

Evidence for (A): the 8-bit coding costs content on Qwen counters (46.0 coded, 50.2 exact). On Falcon both starting codes are causes (+3.13 for the state, +2.00 for the KV). Coding the state more gently changes length on maths (399d). Evidence for (B): nothing lowered is close to the method in content.

I find (A) more likely for the state, but it is not measured on the cells that count. KL cannot decide it, because KL has ordered rounding types against the answers twice (E-0190 r23; facts line 13).

**3. The one test**

Step 402's 2×2 ported to the Qwen main cells: 8K and 4K, 200 items × 2 seeds, **nothing lowered**, one engine and slot count.
- **Arms:** CC (coded state, coded KV), XC (exact state), CX (exact KV), XX (both exact).
- **Read-out:** the share of texts that end within each item's .50 wall token count, taken from X's byte arithmetic for that length class. Accuracy, tokens to `</think>` and failure types go beside it.
- **M = 3 points**, the project's bar on main cells.
- **U = (XX − CC ending share) × P(right | ended) ≈ .97.** Nothing on file gives it for these items, so this run *is* the measurement of U that `gap.md` asks for.

Owed 76 (CPU, from the saved r996 texts) comes first as a cheap proxy.

What to do after each outcome:
- **XX − CC upper end below 3 at both lengths:** the wall is task length, not coding. No code and no score of ours has room at .50 on these cells, and the user is told that plainly.
- **XC − CC ≥ 3 with the interval above 0:** contribution 2 has its problem. Derive a state code that keeps the text at the exact model's length at the same bytes. Read-shaped rounding once in 9 writes (KL .51 to .58 at 3 to 6 bit, step 373) is untested in answers and would be the first candidate, against once-in-9 alone.
- **CX − CC ≥ 3 with the interval above 0:** the user is asked whether KV may start above 4 bit while memory is free.

**4. What not to do now, and which decisions were wrong**

Not now:
- more order, price or horizon tests (owed 87 and 25 have lost their reason)
- new roundings judged on the counters
- stochastic rounding (+1.6 on Falcon, below its bar)
- adopting once-in-9
- the 2-bit floor bytes (already under M)
- more draws of Og against Ol

Owed 2 (equal measured peak) and owed 43 (running the rivals' original code) come before any claim, not before this test. Owed 88 is parked.

Wrong decisions:
- **02:07 (and the 406 follow-up):** read-shaped rounding was declined in answers because "a code only moves length there". At .50, length *is* the loss, so that is the reason to test it, not to decline it.
- **The 406 follow-up ("the state code next, judged on the counters' content (405)"):** it picks the wrong endpoint. Content is intact on the main cells, and once-in-9 went the wrong way there.
- **Og kept as "the method":** should be told to the user as having no measured edge over the plain rule.

**5. What was asked in particular**

No loss is left for score and search on these cells. One lever could be left for the state's quantization, and only if (A) holds.

Nearest published work:
- [2611.12127](https://arxiv.org/pdf/2611.12127) and 2612.29580 show that rounding the state makes thinking longer. They work at 16 bit from the first token, with no KV separated and no memory cap.
- BDR (2610.15709) lists read-weighted rounding as open, and my search found no paper on it ([2609.30950](https://arxiv.org/pdf/2609.30950), [LeapQuant](https://arxiv.org/pdf/2609.38166) and [PACE](https://arxiv.org/pdf/2610.29545) are the nearest).
- The strongest rivals (PM-KVQ, [2611.38968](https://arxiv.org/pdf/2611.38968)) are in the comparison. Downshift is waiting on the user.

A question for the user: may the exact-state / exact-KV rows (question 2) be run on the main cells, since this test needs them?

Requirements:
- 12-27 17:48 "같이 점진적으로 낮출떄 어떻게 점진적으로 낮추느냐가 이 연구의 기여잖아": the order tests say this decision earns nothing visible on these cells; told as such, not claimed.
- 12-28 06:13 "어떤 기준을 가지고 state 와 kv를 낮출지를 결정할 수 있는게 우리 기여점": no room for a criterion within the wall (0 to 2 points); the test asks what is left.
- 12-28 07:58 "양자화 오차로 발생하는 문제중 하나가 출력을 끝내지 못하는 거고 … 우리 방법에 잘 녹여서 쓰면 되는 거 아닌가": ending is used as evidence of coding error, not as a score.
- 12-26 02:44 "출력을 끝내지 못한다 자체로 어떤 score 나 탐색 방법을 만드는 건 좀 휴리스틱": no score is built from ending; a code would be derived from how the stored error forms.
- 12-30 20:29 contributions 1 to 3: contribution 1 told as not shown; contribution 2 depends on this test.
- 12-31 02:27 "하이브리드 모델들에 일반적으로 통용되는 방법": the same 2×2 as Falcon's step 402, so the two families compare directly.
- 12-28 15:50 "성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임": the lead over the rivals is not counted as ours.
- 12-29 15:1x "망각을 잘해서 정확도를 올리는건 원본에도 해당하는 거라 분배랑은 상관 없고": the comparison is against the exact model's own length, not shorter than it.
- 12-23 "배분을 바꿔가면서 시험하는 건 필요할떄만": no width plan changes; all four arms lower nothing.
- 12-26 22:37 "기준 없이 그냥 강제로 끊는게 의미가 있냐는 말임": natural endings only; the wall comes from byte arithmetic, not a chosen cut.
