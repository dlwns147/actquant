**Recommendation:** stop looking for a better score at the settled caps. First run one cheap test that measures whether any score or search can matter at all, on Falcon-H1R-7B, the only hybrid where real content room was shown.

**1. What the user wants, and what the results show**

The user wants a principled score and search of our own, plus a state code for widths that fall during generation. It should hold on hybrids in general and not be a mix of published parts (12-27, 12-28, 12-30, 12-31).

Ruled out:
- heuristics
- scores built on "the text does not end"
- scores built on accuracy
- gains from forgetting that also appear in the original model
- forced endings
- grouping and token positions
- FP16 state
- further rival variants, and GGA+PW with a fixed KV split (01-01)

What the results establish:
- **Which unit falls is worth nothing in answers.**
  - Our head score lost to GGA's order on Falcon: −0.92 [−1.78, −0.10].
  - The KV-order claim was withdrawn: +1.25 [−1.4, 3.9].
  - Rescaling the state/KV exchange rate is flat.
  - Head ranking beats a random order by +3.8, mostly by more texts ending.
- **What does win:**
  - Lowering only when the next token does not fit ("delay"): +2.7 lines on Qwen, +4.3 on Falcon.
  - Letting the state fall: +8.0 at .50, but only through reach (texts get further before memory runs out).
- **All of the method's cuts together cost about nothing on the Qwen counters:** −0.13 / +0.42 against nothing lowered.
- **The Qwen loss is at the start, not in the cuts.**
  - Uncompressed is +7.1 / +5.7 above nothing lowered.
  - Of that, coding the 8-bit state at every write is +4.2 and the engine about 1.4.

What the facts leave out:
- At .60 the method has no lead over PM-KVQ on the 5-bit GGA+PW state at any length.
- The "delay" rule is essentially Downshift's (2612.18060 §3.4, opened). It lowers precision when an allocation fails, sized by the shortfall, in an offline per-layer damage order. It covers KV only and has no single-request accuracy test.

What is unexplained: rounding the state once in 9 writes makes maths texts end *later* (−6.0 on maths; right where both arms ended +0.68). The published account says the opposite: rounding at every write stalls forgetting and makes texts longer (2612.29580, 2611.12127).

**2. The cause**

A contribution is sought in the decision rule where that rule has almost no room. Three rival readings:
- **(a) The cuts lose no content anywhere.** This predicts that nothing lowered minus the method is below 1.9 lines on Falcon as well.
- **(b) The cuts lose content on Falcon.** Falcon has room: uncompressed 44.0 against the best rival 34.0, and the method is at 38.6. This predicts nothing lowered minus the method ≥ 1.9 there.
- **(c) The loss on Falcon is the start code, as on Qwen.** This predicts uncompressed minus nothing lowered carries most of the 5.4-line gap.

(a) and (c) fit Qwen best. Falcon has never been measured with nothing lowered.

**3. The test to run first**

**Falcon-H1R-7B, counters, cap .50 of 14,336 tokens.** Use the same 100 texts, seeds, state code (once in 9 writes) and KV code as step 398.

| Arm | Status |
|---|---|
| Nothing lowered: state at 8 bit + PW, KV at 4 bit | New, the only GPU run (under 1 GPU-h) |
| G2 (the method) | On file, 38.6 |
| Uncompressed (vLLM) | On file, 44.0 |

**M** is 1.9 lines, the project's bar on counters. **U** for any score or search is "nothing lowered minus G2": a perfect order can at most win back what the cuts cost.

On Qwen, U is already below M or at it:
- counters: upper end +1.95 (r5181);
- main tasks: 0 to 2 points within the memory wall (facts, line 23, against M = 3).

After each outcome:
- **Falcon's U below 1.9 (upper end):** the score/search lever is closed under the settled caps on both families.
  - The claim then becomes the finding: at a hard cap, unit scores are interchangeable (ours, GGA Eq. 8, PM-KVQ, Downshift's profile); accuracy is set by reach and timing; and the state falling in the same shortfall-driven queue is the part no published method has.
  - Every remaining GPU-hour goes to the start code (below).
- **U ≥ 1.9 with the interval above 0:** the score work moves to Falcon. Cuts priced from the already-lowered prefix (owed 25) come first; Qwen is dropped as the judging model.

Second, whichever way the first test goes: the state-code conflict. On the 182 maths items × 2 seeds at 8K where the once-in-9 arm lost, with nothing lowered, run four arms:
- A: exact state
- B: coded at every write
- C: once in 9 writes with replay
- D: every write with the replay queue (owed 82)

Read ended by 8,192 tokens, length, and right among ended. Each reading predicts:
- **Every-write coding acts as extra forgetting:** A ≈ C, both ending ≥ 3 points later than B, and D ≈ B.
- **The queue format is the cause:** D ≈ C.
- **The published stall account holds:** A ends earlier than B.

**4. Not to be done now, and earlier decisions to revise**

- **Stop these lines:** new head-score forms, exchange-rate rescaling, KV-order variants, and new rounding periods (U 0.70 < 1.9).
- **Drop "the 2-bit floor first" (decided 11:47); its reason is gone.**
  - Even with zero queue and scale bytes, the floor frees 768 × 2,112 B ≈ 1.6 MB, about 340 two-bit tokens.
  - Scaled from the .50→.60 gains (9.2 / 8.1 / 5.1 points for 5.4 / 9.0 / 16.1 MB), that is at most about +2.7 at 4K, +1.4 at 8K and +0.5 at 16K, all below M = 3.
- **Step 399 d's veto of once-in-9 rests on a criterion the user rejected.** It was vetoed for texts ending later, and the user does not credit ending or forgetting to allocation (12-29). It should read "held until row A", not "rejected".
- **Owed items:**
  - Must come first: 82, before any once-in-9 claim; 2 (equal measured peak) and 43 (checks against the original code), before any table.
  - No longer needed: 22, since our head price is retired.
- **Claim limits:** no claim of on-demand KV lowering as ours; it belongs to Downshift. The lead over rivals at .50 is reach, which the user already called rivals using memory badly (12-28).

**5. The particular question**

What ends the project with something of its own depends on the Falcon ceiling. If the cuts cost content there, the decision rule can still be the contribution and must be shown there. If not, the honest result is the finding above plus whatever the state-code test shows. It holds against Downshift, whose profiled order is shown only in divergence, not answers, and which has no state. It also holds against PM-KVQ, MultiAlloc and 2611.38968, none of which lower a recurrent state during generation. Downshift, the strongest runtime method, is not in our comparison and should enter it as the KV-only rival.

Questions for the user:
- If no unit score can win under your caps on either hybrid, may the claim be this finding (timing and a falling state matter, the score does not) instead of a new score?
- May Downshift be ported as a baseline?

**Requirements:**
- 2026-12-27 17:48 "같이 점진적으로 낮출떄 어떻게 점진적으로 낮추느냐가 이 연구의 기여잖아": tested by the Falcon ceiling, which says whether HOW can matter at all.
- 2026-12-28 06:13 "어떤 기준을 가지고 state 와 kv를 낮출지를 결정할 수 있는게 우리 기여점": U of that criterion measured before any more score work.
- 2026-12-29 17:00 "더 나은 점수, 방법, 해결책을 찾는게 목표": U < M closes a lever instead of claiming it.
- 2026-12-29 15:1x "망각을 잘해서 정확도를 올리는건 원본에도 해당하는 거라 분배랑은 상관 없고": step 399 d's veto re-read; row A decides.
- 2026-12-26 20:31 "어떤 기존의 방법을 받아들일거면…": delay credited to Downshift; the falling state is the extension of our own.
- 2026-12-31 02:27 "하이브리드 모델들에 일반적으로 통용되는 방법": the test is on Falcon, a second family.
- 2026-12-28 15:50 "성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임": the lead by reach is not claimed.
- 2026-12-28 00:38 "다른 연구 3개 베이스라인 말고 다른거는 측정하지마셈": Downshift's port is asked of the user, not run.
- 2027-01-01 00:58 "GGA+PW + KV 고정 배분 는 재지 마셈": not in any arm.
- 2026-12-23 "배분을 바꿔가면서 시험하는 건 필요할떄만": no plan swaps; a ceiling row and a fixed-plan code test only.
