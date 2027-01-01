## Test whether the right allocation depends on the prompt

**I would test contribution 1 first.** Every current schedule makes the same decisions for texts with the same prompt length and memory limit. We have tested many ways of ranking cuts globally. We have barely tested whether the same ranking should apply to different texts.

### What the results establish

The method buys room to finish. At .50, across MATH, ZebraLogic and KOR logic, it scores 56.7 against 49.3 for PM-KVQ on GGA+PW averaging five bits. Counting only answers inside that rival’s memory limit reduces the advantage to 1.8 points [−2.2, 5.8]. At .60 the full advantage is 2.9 [−0.7, 6.4]. These are ledger comparisons. The measured-peak correction in step 414 preserves a 6.75-point advantage at 4K, with peak verification pending.

There is evidence that allocation matters. Step 397 earns 3.81 points over shuffled KV heads. Step 399 earns 2.68 counter points by delaying identical cuts. Neither establishes that our score beats a competent published order. Step 396 withdrew that claim.

One important omission from the facts is `read406.txt`. Comparing our joint queue with dropping state to mean five bits when memory fills and then lowering KV first, our advantage is **−4.12 at 4K and +4.00 at 8K**. The differences shrink to −1.25 and +1.25 on fresh draws. Among answers both finish, accuracy is almost identical.

### Competing causes

My leading explanation is that the common memory limit dominates, while sampling variation obscures relatively small differences between competent schedules. A second possibility is that averaging over texts cancels reproducible differences in which memory matters. A third is that length alone determines the preferred schedule.

The second predicts positive agreement between independent estimates of the same prompt’s schedule advantage, even after removing the length and task means. The first predicts zero. The third predicts agreement before that adjustment and zero afterward.

### The first deciding test costs no GPU time

Use the existing step 406 records identified by `code/read406.py`. Compare Og/Ov against Ot/Ou, four paired draws per item, 200 items each at 4K and 8K, .50. Verify distinct sampling seeds. Use natural graded correctness, capped answers wrong.

For item \(i\), draw \(s\), let \(d_{is}\) be joint minus plain correctness. Let \(\delta_i\) be its expectation over sampling. Within each length, calculate

\[
m=E_i\delta_i,\qquad
q=E_i\left[\frac1{12}\sum_{s\ne t}d_{is}d_{it}\right].
\]

Independent draws make \(q=E_i\delta_i^2\) in expectation. Twelve counts all ordered pairs of four draws. The gain of a perfect prompt selector over the better fixed schedule is bounded by

\[
\frac{q-|m|}{2}\le G\le\frac{\sqrt q-|m|}{2}.
\]

This follows from \(\delta^2\le|\delta|\) and Cauchy–Schwarz. Also report the actual gain from choosing by three draws and judging on the fourth, rotating all four, ties split equally. Repeat the calculation within task and length to separate task effects. Bootstrap whole items, preserving draws, using step 406’s 20,000 resamples and simultaneous 97.5% intervals for the two lengths.

**M = 3 accuracy points**, the existing step 407 decision threshold. **U is unknown** until this calculation. Use the upper confidence limit of the bound, accounting jointly for uncertainty in both moments. A negative estimated second moment indicates sampling uncertainty.

- Upper bound below three at both lengths kills prompt selection between these schedules there.
- Lower bound or held-out selection gain above three justifies developing the score.
- Otherwise tighten the bounds once using the fourth moment from the four independent draws, then park an unresolved result.

This diagnostic uses answers solely to establish room. It cannot select a deployed plan.

### What to build if it passes

At first memory pressure, compare the two feasible schedules by replaying their proposed cuts on the same recorded prefix. Measure how often the changed logits reverse the sampled token under identical sampler randomness. The score estimates the probability of changing a generation decision, including its direction relative to competing tokens. Choose the smaller probability. Its assumption is that preserving decisions on the observed prefix predicts preservation during subsequent generation. Test that assumption before optimizing replay cost.

Include owed 93’s published-order schedule before any new answer contest, all three tasks, both caps, fresh items, measured peak and throughput. Owed 25 precedes any broader head-level closure. Owed 2 and 92 concern memory verification. The remaining debts do not precede this file-only test.

### What to stop

Step 407 incorrectly treated unchanged starting precision as a universal ceiling. Keep its measured contrast. Drop that inference. W4 alone is a reference, and matching its accuracy at minimum memory supplies no mechanism.

Defer further state corrections. Step 410 reduced read error while increasing KL, and step 399d improved counters while losing three main-task points. Neither supports another correction yet.

[MetaKV](https://arxiv.org/abs/2609.07966) already selects configurations per prompt using predicted correctness. [PM-KVQ](https://arxiv.org/abs/2505.18610) lowers KV progressively. [GGA+PW](https://arxiv.org/abs/2610.39931) allocates recurrent precision. The [joint study](https://arxiv.org/abs/2611.38968) compares joint widths and feedback. None establishes label-free selection between falling joint schedules. The strongest measured fixed-state combination is already included. The stronger simple dynamic control remains owed.

Requirements:
- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Both candidate schedules lower both memories under one fixed per-text cap.
- 2026-12-26 — “출력을 끝내지 못한다 자체로 어떤 score 나 탐색 방법을 만드는 건 좀 휴리스틱할 수 잇음 물론 그게 중요한 원인일 순 있겠지만 어떤 근본적이고 수학적인 모델링 같은게 제얀되어야 함” — The proposed score models changes in sampled decisions. Completion remains a diagnostic.
- 2026-12-28 — “정답률을 직접 사용하는방법이잖아” — Correctness establishes the opportunity and judges the method. It never enters the deployed score.
- 2026-12-28 — “아니 나중에 확장할 일이지 지금할일이아닌데” — Shared memory across texts remains deferred.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Prioritize the score and distinguish its contribution from the state codec and memory utilization.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — The first diagnostic is limited to Qwen. Generality requires a subsequent independent hybrid test.
- 2027-01-01 — “GGA+PW + KV 고정 배분 는 재지 마셈” — No new fixed-split comparison.
- 2027-01-01 — “80%까지는 당장 재지 말고, 점수 부분에서 gap 이 없나?” — Stay within .50 and .60 and measure the remaining opportunity for selection.
- 2027-01-01 — “W4만 적용하고 상태와 KV는 원본 그대로 둔 기준 행을 수학·퍼즐에서 재도 될까요?  <- 왜 믈어보는 거지? 그리고 아직도 태스크는 수학 퍼즐이 다인가? 저번에 설정하지 않았나 ?” — Use all three main tasks in the prospective contest. The existing four-draw diagnostic covers only two.
- 2027-01-01 — “W4만 적용한 모델과 정답률이 같은 가장 작은 메모리 <- 뭔소리지? 이게 의미가 있나? 우리 기여 관련해서 근본적인 원인과 해결책에 대한 진행이나 프로세스는 어케 됬는데” — Keep the original objective and test a specific unresolved cause before developing the proposed solution.