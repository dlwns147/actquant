## Test whether the two memories actually need a common price

The strongest defensible finding so far is that **the timing of compression matters independently of the final precision**. The next question is whether a hybrid benefits from exchanging state bytes for KV bytes *before* KV reaches its minimum width. That decision could justify a joint search method.

### What the evidence says

- On Qwen, delaying the same 128 KV cuts until needed earns 2.68 points [1.06, 4.25] on counters, including 3.21 on lines both arms wrote (r5175). Falcon shows a similar advantage of 3.97 points (r5197).
- Allowing state to fall earns 8.0 points [4.6, 11.3] over a fixed five-bit state with the same gradual KV policy. Inside the rival's reach the difference is 3.44 [−0.1, 6.9] (r5142).
- The results omitted from the latest summary matter. Our KV ranking beats a permutation by 3.81 points (r5169), but fresh samples against the published layer order give only 1.25 [−1.4, 3.9] (r5165). Choosing sensible units matters. The particular score remains unproven.
- Once-in-nine coding loses three points overall, six on mathematics, despite improving counter completion (r5206–7). The deficit begins before compression on some mathematics items. The evidence cannot attribute it to falling widths.

The leading explanation is that gradual compression avoids unnecessary exposure to low precision, while state supplies additional capacity near exhaustion. A competing explanation is that some state heads are sufficiently cheap to lower early that protecting KV improves answers even at identical reach. Earlier measured exchanges support this possibility specifically for KV going from three to two bits (r2309, r2376). A third explanation is that a fixed intermediate state already buys nearly everything.

### One test first

Run a **matched-reach comparison** on Qwen3.5-4B W4, the existing .50 cells at 8K and 16K, paired by item and sampling seed.

| Arm | Decision when the next token exceeds memory |
|---|---|
| Og | Existing common-price queue |
| L8 | Lower KV until every unit is at two bits, then lower state |
| L5 | Start with the existing GGA+PW five-bit-mean plan, lower KV until every unit is at two bits, then lower state |

Within each memory preserve Og’s respective head order, recomputing eligibility after each cut. Use its existing widths, nearest rounding every write, eight PW slots, exact prompt and recent window. Repeat cuts until the token fits. Stop at the common two-bit floor. L5 continues the existing Oa policy beyond its former stopping point. Five is the strongest measured fixed-state comparator. Eight is the prescribed start. L8 implements the published state-protection recommendation as an experimental control.

Resolve owed 2 first. Charge packed allocations, temporary buffers and scales at identical batch size. Verify identical maximum supported lengths and prefix parity wherever decisions coincide. Record throughput, first differing cut, correct answers, natural endings and accuracy by the old Oa limit.

**M = 3 accuracy points**, the existing main-task decision threshold. **U is unknown** against these stronger controls. Before generation, replay their byte schedules against saved Og outputs. For each control, bound Og’s possible advantage by the percentage of all items Og answered correctly after the first differing decision. Earlier identical trajectories cannot contribute. Take the smaller bound against the better control. If below three, retire this exchange rule. Otherwise run the smallest paired pilot within three GPU-hours, then extend once to the existing 200 items × two seeds per length if unresolved.

Use simultaneous paired 95% intervals over the two contrasts. A gain of at least three with both lower bounds positive warrants replication on Falcon and attribution to the displaced KV cuts. Either upper bound below three retires the common price as a material improvement over that control. If L5 matches Og, test the remaining fixed widths with the same continuation. If L8 matches Og, pursue the simpler staged allocation and quantify its computational savings. Park unresolved comparisons after the extension.

### What changes

The earlier rejection of KV-first as merely a hand order lost its justification. The [joint hybrid study, §6](https://arxiv.org/html/2611.38968v1) explicitly recommends protecting state at long context. Its static experiments leave this dynamic comparison open. [Downshift](https://arxiv.org/abs/2612.18060) already reclaims KV under pressure, and [ARKV](https://arxiv.org/abs/2603.08727) manages KV under a cap. Neither decides when to sacrifice recurrent precision. Downshift deserves a subsequent matched-policy comparison. Its nested codes and serving objective would confound this first attribution test.

[PM-KVQ](https://arxiv.org/abs/2505.18610) with [GGA+PW](https://arxiv.org/abs/2610.39931) is already represented, subject to owed 43, 49 and 52 before publication. Its simplest strengthened version is L5.

Defer further head scores, rounding predictors and queue formats. Owed 25 remains necessary before ruling out head-level improvements. Owed 82 remains necessary for a rounding attribution. Neither blocks this test. Owed 84 is a separate Falcon baseline check. The remaining model-specific audits retain their original scope.

Requirements:
- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Compare dynamic allocations under one measured cap.
- 2026-12-28 — “단계적으로 낮추는게 의미가 있는게 아니라 어떤 기준을 가지고 state 와 kv를 낮출지를 결정할 수 있는게 우리 기여점이라니까?” — Isolate the decision between the two memories.
- 2026-12-28 — “우리만의 기여점을 계속 찾아서 테스트 해야함 지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임” — Give the rival gradual cuts and equal reach.
- 2026-12-29 — “기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지” — Retain the simpler method if the common price adds too little.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Require cross-family replication.
- 2026-12-31 — “왜 계속 원본이랑 다르게 구현된게 많지? 그냥 처음부터 다시 확인해봐 다른것도 뭐가 있는지” — Require original-code checks before published-method claims.
- 2027-01-01 — “GGA+PW + KV 고정 배분 는 재지 마셈” — Both controls dynamically lower KV and eventually state.
- 2027-01-01 — “제미나이 사용 중지” — No Gemini consultation.