**Keep Og as the working method. Test whether its advantage comes from protecting the state early, or from choosing better KV cuts.** The existing comparisons change both. Neither the head price nor the precise exchange rate has earned a claim of its own.

### What the results establish

The user wants a principled, efficient decision about which memory to shrink as generation proceeds, with improved answers at equal measured peak memory. Better use of spare capacity alone is insufficient.

At .50 there are two effects.

- **Reach.** Against PM-KVQ with a five-bit average state, Op's 4K gain of 13.2 points comprises −0.2 inside the rival's limit and +13.5 beyond it (`results.jsonl`, r4972).
- **Quality before exhaustion.** At 16K, Og gains 9.0 points, including 7.0 [0.5, 13.5] inside the rival's limit (r5085). On counters it gains 2.62 [0.58, 4.60] points on lines both arms wrote (r5112).

At .60 the reach advantage disappears and the five-bit rival is competitive. But the aggregate conceals a potentially important loss. At 8K, X beats that rival by 9.6 points on puzzles and loses 11.0 on maths. Changing X's codec to Op's recovers 9.3 maths points while losing 6.9 puzzle points (steps 368, 376). Establish whether that trade survives in Og before attributing it to allocation.

The best-supported explanation is that recurrent errors incurred early affect many subsequent reads. A fixed state pays that cost even while memory is plentiful. The early counter hazard ratio against the five-bit rival is .89, falling in significance later. However, better KV selection could produce the same observation. A pure reach explanation predicts zero common-length advantage. It already struggles at 16K.

### One test first

Run a crossed allocation experiment on **Qwen3.5-4B AWQ W4, 16K .50, MATH and ZebraLogic**, using step 383's 200 items, two seeds, sampling and grading. Reuse the two existing corners after checking parity.

| State schedule | PM-KVQ unit order | Og unit order |
|---|---|---|
| Fixed GGA+PW @5 | Existing H | New A |
| Og's gradual state schedule | New B | Existing Og |

Replay the state widths of the corresponding row at each cached length. From the remaining bytes, lower KV until the next token fits. In the PM column replay its layer and width sequence, expanding simultaneous cuts in ascending layer, head, K-before-V order. In the Og column replay Og's KV subsequence. Skip already completed cuts. Keep the same exact prompt treatment, recent window, nearest rounding, PW every write and packed byte accounting. Stop when no legal cut remains. Record actual peak and every width transition.

Primary outcome is right by H's per-item memory limit, unfinished counted wrong. Report natural accuracy separately. Bootstrap paired items, retaining both seeds, with simultaneous 95% intervals for B−H, A−H and Og−B. Report both tasks separately.

- B−H positive and Og−B small supports early state protection.
- A−H positive and B−H small supports KV selection.
- Only Og winning supports a dependence between the schedules. Estimate it as Og−B−A+H.
- If neither reproduces the lead, repeat once on fresh items, then park the mechanism if unresolved.

**M = 3 accuracy points**, the existing step 383 decision threshold. **U for improving Og is unknown.** Seven points over H is no ceiling on improving Og. First calculate the empirical oracle over the four arms from their paired outputs, counting cases where Og fails and another succeeds, divided by all draws. If its upper confidence limit is below three points, abandon selection among these schedules. If its lower limit reaches three, test whether calibration predicts the winning schedule. Otherwise repeat once.

### What would follow

If early protection wins, derive the cost of a cut from the accumulated future read error **starting from the already compressed state**, including the change in subsequent writes. Compare equal-byte alternatives from identical stored prefixes, as owed 25 requires. The earlier age-only correction saved just 0.2–1.2% forecast damage. This proposal must demonstrate a different ordering and an answer gain before adoption.

The 04:39 decision to credit the exchange rate from a three-point loss was premature. The independent draws support only one direction. Keep GGA's simpler ordering. Do not reopen dither, stochastic rounding, head pruning or the fixed-split arm.

Complete owed 2, 43 and the applicable parts of 49/52 before a published-method, equal-peak claim. At .50 explicitly identify the infeasible integer program and two-bit fallback. Owed 61 is answered by step 388. The other-model, rounding, and .80 obligations do not gate this test.

[PM-KVQ](https://arxiv.org/pdf/2505.18610) progressively lowers KV, [GGA+PW](https://arxiv.org/abs/2610.39931) allocates recurrent precision, and [Shin](https://arxiv.org/abs/2611.38968) studies their joint budget with uniform widths. None establishes which schedule causes the common-length gain here. The strongest measured practical rival, PM-KVQ @5, is included. Its public-code pairing remains essential at .60.

Requirements:
- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Test both memories under one fixed cap.
- 2026-12-28 — “PW는 모든 state quant 에 넣는게 아니냐고” — Keep PW in every arm.
- 2026-12-28 — “우리만의 기여점을 계속 찾아서 테스트 해야함 지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임” — Separate reach from accuracy within common reach.
- 2026-12-29 — “기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지” — Require measurable improvement over Og.
- 2026-12-29 — “토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까” — Retain head-level decisions.
- 2026-12-31 — “왜 계속 원본이랑 다르게 구현된게 많지? 그냥 처음부터 다시 확인해봐 다른것도 뭐가 있는지” — Require reference parity and disclose adaptations.
- 2027-01-01 — “GGA+PW + KV 고정 배분 는 재지 마셈” — Exclude the fixed-split arm.