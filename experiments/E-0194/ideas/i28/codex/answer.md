## Recommendation

Keep X as the incumbent. **Test read-shaped rounding without dither or write correction on the actual falling-width schedule, in free generation at 8K and .60.** Separate what it earns after a head is lowered from what it earns while the head is still at eight bits. Contribution 2 remains unproved.

### What stands in the way

The goal is better long-generation accuracy at the same measured peak memory, with one practical rule for hybrid models. The user doubts gains attributable to poor memory use by competitors, task-specific ways of ending reasoning, and hand-picked corrections.

The allocation result is real within the tested conditions. At .50, Op beats the strongest PM-KVQ form by 13.2 points at 4K and 7.5 at 8K. At 4K .60 it trails by 2.0, with an interval spanning zero. At 8K .60, X's apparent tie hides **+9.6 on puzzles and −11.0 on maths** (`results.jsonl`, r4939). The five-bit competitor deserves priority.

Two further results matter.

- At 8K .50, 7.5 of X's 12.2 points over five bits come from additional reach (r4749). At 16K .50, X still leads by 6.8 within that competitor's reach (r4963). Reach explains part of the gain.
- The state code has evidence beyond KL. At .60 it gains 2.53 [0.90, 4.23] correct counter lines per hundred over Op (r4928). This diagnostic does not establish benchmark accuracy or identify which component helped.

### Cause and method

My leading explanation is persistent rounding error in directions that later queries read. For state error \(E\) and query \(q\), the squared read error is \(\|q^\top E\|^2\). Rounding elements independently ignores cancellation between their contributions. The earlier matched-error RSR versus FLIP intervention (E-0190 r8) supports direction sensitivity. Mean write correction alone predicts a substantial improvement that step 377 did not find.

Two alternatives remain. Damage might start mainly at eight bits, or lower read error might simply prolong reasoning. The latter deserves serious weight. Encoding once every nine writes cut long-replay KL by 61%, yet its repriced predecessor lost 4.5 accuracy points at 8K .60 (r3918).

Use `code/hy377.py` R/1 and `kern373.py` unchanged as the numerical specification. At each matrix write, walk rows in stored order. For each column maintain the running eight-dimensional projected rounding residual. Choose the adjacent alternative to nearest exactly when the kernel's incremental cost is negative, then update the residual. Retain the existing calibrated projection and coefficients. Set dither phase and correction coefficients to zero. Keep eight FP8 write pairs, encode every write, and recode once directly to the final requested width at a cut, as `cut365.py` does. No extra persistent state. The proposed contribution concerns repeated writes **after** narrowing. The existing cut itself uses no RSR.

### One deciding test

Use fresh Qwen3.5-4B W4 maths and ZebraLogic items, 200 total × two coupled seeds as in step 376, exact prompt pass, natural termination, unfinished wrong. Freeze X's actual joint schedule for each prompt. Run five arms:

1. Op, nearest throughout.
2. RSR only while a head remains at eight bits, nearest thereafter.
3. R/1 throughout.
4. Incumbent X.
5. PM-KVQ with its sensitivity program and five-bit GGA+PW.

Share identical prefixes until the first differing operation. Verify duplicate agreement, packed-code parity, measured peak including transitions, and tokens/s. Report paired simultaneous 95% intervals clustered by item, task scores, reach split, first differing logits and termination distributions.

**M = 3 accuracy points**, the existing step-305 adoption threshold. **U = 34.0 points** against X on the recorded cell (`results.jsonl` r4939, 100 − 66.0). Even repairing every wrong answer cannot exceed this. Fresh-item U is unknown. This existing codec's smallest direct comparison measures it.

Adopt provisionally if arm 3 gains at least three over X, with positive simultaneous lower bounds against X, Op, arm 2 and five bits. Arm 3 beating arm 2 identifies value after narrowing. If arm 2 accounts for the gain, pursue starting-state storage instead. If KL improves alone, retire this accuracy claim. An upper bound below three against X kills replacement. Otherwise allow one stronger paired test, then park uncertainty. A pass requires replication at .50, 16K and on H1R.

### What waits

Finish owed 43, 49, 52 and 47 for comparator fidelity and attribution. Owed 57 is substantially answered. Slot reuse, fill competitors and stochastic head selection can wait. Step 305's rejection of fill for main-task accuracy stands. Its broader rejection of codec improvements went too far.

[BDR](https://arxiv.org/abs/2610.15709) protects update direction. [GGA+PW](https://arxiv.org/abs/2610.39931) allocates widths and buffers writes. [PM-KVQ](https://arxiv.org/abs/2505.18610) progressively compresses KV. None establishes this post-narrowing read intervention. The strongest measured combination is included. [Joint error feedback](https://arxiv.org/abs/2611.38968) remains incompletely compared because its residual must fit the cap. Do not rerun the prohibited fixed split.

Requirements:
- 2026-12-19 — “같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨” — Preserve packed storage and measure throughput.
- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Test the actual joint schedule under a fixed cap.
- 2026-12-27 — “아 그래서 8비트 pw를 상한으로 두고 하라 했잖아 16비트는 안좋다는 걸 너도 잘알잖아” — Start at eight bits with PW.
- 2026-12-28 — “dynamic state mixed precision 만의 보정식이 기여점이 될건데 휴리스틱 베재하고 논의해서 프로세스 밟아봐 기존 연구도 참고하고” — Isolate the value of rounding after narrowing without tuning a new threshold.
- 2026-12-29 — “기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지” — Require improvement over X itself.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Separate allocation from the state codec and judge the complete method.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Require cross-architecture replication before generalizing.
- 2026-12-31 — “2611.38968의 상태 코드 대신 GGA+PW 코드를 씀 <- 이거 처리했나? PM-KVQ의 층별 민감도와 정수계획이 없고 전 층이 똑같이 내려감. 기록에는 있다고 잘못 적음 <- 이건 왜 안하는 거지? 상태 반올림: 우리는 9번 쓸 때 1번, 비교 대상은 매번 <- 이건 뭐에 맞춰서 하는게 맞지?” — Use the repaired allocator, align write frequency and disclose remaining fidelity gaps.
- 2027-01-01 — “GGA+PW + KV 고정 배분 는 재지 마셈” — Exclude that arm.