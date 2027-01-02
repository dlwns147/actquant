## What the evidence supports

**Stop the hand-picked head experiments. Keep the joint allocator as the baseline. Investigate why changing precision changes whether a model finishes work it has already solved.**

The user wants two contributions under fixed memory as generation grows — an efficient score and search for joint KV and state precision, and a better way to quantize the changing state. Neither contribution has yet been established independently.

The joint queue first appeared in steps 178–179. It lowers precision as memory fills, trading estimated damage against bytes released. Step 383 replaced our state ranking with published GGA+PW after ours lost 3.75 percentage points. Step 389 established only one side of the proposed KV exchange rate. Step 396 did not establish superiority over PM-KVQ’s measured ranking.

The practical result stands. At matched measured peak memory, step 420 gained 5.53 points [2.52, 8.62] over PM-KVQ with five-bit average state across three tasks at .50 on Qwen. Much came from completing more answers. At .60 superiority remains unproved. The simple alternative that starts at five bits and lowers KV first remains competitive (406).

## What to give up

The write-frequency idea is largely a repeat. Steps 299 and 317–318 already tested infrequent rounding and per-head periods. PACE’s corrected prediction matched ours. Step 399 found that rounding once every nine writes helps counters but hurts reasoning. Its advantage in KL persisted even on self-generated text (423).

The new finding is that **which heads receive that treatment matters on counters**. The 98 came from a severe fixed-width puzzle intervention (225), the 77 from a hand-selected slowest tenth. Neither selection follows from a theory of write frequency. Steps 443–445 replicated a 3.75-point difference between two groups, but matched only layers. Step 446 corrected that claim. Step 444’s proposed split lost 7.88 points against rounding every write.

There is no demonstrated prize over the best simple alternative. On counters at .60 the best tested random split scored 51.1 against 50.7 for uniformly infrequent rounding, just 0.4 points on one draw. The replicated comparison between groups cannot establish improvement over either. At 8K .50 the proposed split’s upper confidence limit against every-write rounding is −4.50.

Use the investigation’s decision thresholds of three accuracy points and 1.9 counter points provisionally. The user never specified them. The ceiling for unrestricted better allocation remains unknown. Step 427’s perfect choice recovered at most 0.75 points [0.12, 1.50] **among jointly finished outputs of four orders**. Its natural-answer oracle recovered 10.6, falling to −0.50 on another draw. Step 432 excludes three points from restoring eight-bit state in its tested cells. Neither bounds a different dynamic policy.

## The next line

Test whether recurrent rounding impairs the transition from an already correct intermediate solution to a final answer, against the rival explanation that compression prevents reaching the solution in the first place, and end this line if removing late rounding cannot recover three points.

E-0187 r51 already showed that exact later writes shortened post-solution reasoning by 1,422 tokens under older fixed formats. What remains untested is whether that mechanism predicts **joint dynamic allocation decisions**. [PM-KVQ](https://arxiv.org/abs/2505.18610) prices progressive KV compression, [ThinKV](https://arxiv.org/abs/2510.01290) uses thought importance and eviction, and [EvolKV](https://arxiv.org/abs/2509.08315) searches downstream performance directly. None establishes this mechanism. Agreement already mostly measured completion (425–426). Direct accuracy search alone would repeat the user’s objection.

### Tests in order

1. **Saved outputs, zero GPU-hours.** Stream step 444 and 383 puzzle trajectories on a CPU worker. Reuse E-0187’s grid parser. Record first complete correct grid, subsequent corrections, natural ending and correctness. Count every failed baseline draw containing a correct grid before its deadline. Divide by all draws. This is the maximum recoverable by rescuing those cases alone. Bootstrap by item. If the upper limit is below three points, retire that rescue. Otherwise proceed.

2. **Remove later rounding, approximately 2–5 GPU-hours.** Replay baseline prefixes through the first correct grid, retain the decoded state, then fork identical sampling streams into ordinary versus FP32 subsequent state updates. Preserve KV cuts, batch, deadline and initial state. Count gains over all original draws. If the upper limit is below three, retire late rounding. If uncertain, double draws once, then park. If the lower limit reaches three, continue.

3. **Test a deployable signal, approximately 4–8 GPU-hours.** On separate calibration puzzles detect the first complete internally consistent grid without gold labels. At that prefix compare every-write and nine-write rounding under identical falling widths and bytes. Estimate the probability of natural completion without revising the grid. Reject if selecting the better cadence cannot gain three points over the better uniform cadence on untouched items.

4. **Generalization, approximately 15–30 GPU-hours.** Only after success, test the same transition principle using independently checkable intermediate answers on MATH and KOR logic, then another hybrid. Require three points over the strongest matched simple policy, measured peak parity and reported throughput. Failure limits the claim to puzzles.

Do not resume hand-picked splits, KL predictor searches, one-bit values, wider caps or fixed GGA+PW comparisons meanwhile. Costs are estimates. Obtain independent proposal review before implementation.

## Tell the user today

Our joint allocation improves accuracy by 5.53 points in the strongest completed comparison, mainly because more answers finish. We have not proved that our score or state quantizer deserves that credit. The latest head experiment repeated an older idea and failed on reasoning, so the next test should establish whether rounding prevents the model from finishing a solution it already has.

Requirements:
- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve fixed memory and dynamic joint allocation.
- 2026-12-26 — “기준 없이 그냥 강제로 끊는게 의미가 있냐는 말임” — Judge natural answers at existing deadlines.
- 2026-12-28 — “그니까 정답률에 대한 근본적인 분석을 반영해서 해결책을 제안해야지 accuracy 만 보는게 아니라 토큰 로짓 등 모든 걸 고려해서” — Separate reaching a solution from completing it before designing a score.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Judge the allocator and state method separately.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Require cross-architecture verification.
- 2027-01-01 — “GGA+PW + KV 고정 배분 는 재지 마셈” — Exclude that comparison.
- 2027-01-01 — “80%까지는 당장 재지 말고, 점수 부분에서 gap 이 없나?” — Keep existing caps and investigate scoring.
- 2027-01-01 — “그리고 아직도 태스크는 수학 퍼즐이 다인가? 저번에 설정하지 않았나 ?” — Include KOR logic in the main verdict.
- 2027-01-02 — “ㄴㄴ v 내리는 거 하지마셈 급한거도 아닌데 그니까 성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지.” — Seek gains within the existing precision menu.
- 2027-01-02 — “KL 말고 다른 방향으로 가능한지 다른 모델들과 논의해서 프로세스 밟아봐” — Propose a behavioral score and independent review.
- 2027-01-02 — “그니까 우리 목표 기여 부분에 대해서 계속 관련 연구 찾아서 근본적인 gap, hypothesis, solution, method 찾는게 유일한 진행상황임 계속 프로세스 밟아” — Require a causal intervention before method development.
- 2027-01-02 — “가장 느린 77개가 뭐지? 왜 휴리스틱하게 보이지” — Retire arbitrary head selections.
- 2027-01-02 — “의미가 있나? 예전에 진행했던거 아닌가?” — Identify the repeated experiments, their incremental evidence and their limits.