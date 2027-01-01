## Recommendation

Keep the current allocation as the baseline. Stop refining its ordering on the same Qwen cells. **Test whether the existing state write buffer can absorb the error of compressing the historical matrix, at unchanged storage.** Use the remaining error to price a precision reduction. That gives the two requested contributions a common mathematical basis.

### What is actually blocking progress

**The score.** The current experiments reward delaying compression and reaching more tokens. They provide little incentive to distinguish two competent allocations.

- Step 401 gives the dynamic method 10 points over the best fixed state, just 0.56 points inside the latter's reach.
- Step 406 gives three different schedules 60.7, 60.5 and 60.8% averaged over lengths.
- Step 399 finds 2.68 counter points from delaying identical KV reductions and −0.16 from changing their composition.
- The omitted counterexample is `results.jsonl` r3541. Shuffling state heads loses 12 points overall, **gains 13.2 on maths and loses 33 on puzzles**. Head identity matters enormously. A scalar average can conceal opposite effects.

The mistake was treating unchanged starting precision as an oracle. Step 407's upper endpoint of 1.75 is below M = 3 at .60 for recovering the average measured loss from cuts. It cannot bound every alternative allocation because quantization sometimes improves answers. At .50 the corresponding ending-rate upper endpoint is 3.67, still open.

The setting where a score demonstrably matters is Qwen 8K .50 with competing state-head assignments. Whether one can improve on GGA there remains unknown. The better opportunity is choosing **how to encode each head at each width**, expanding the decisions available to the score without expanding memory.

**The state.** Repeated rounding feeds its own errors back into subsequent writes. Falcon's random-sign intervention leaves 2.5% of excess KL, and exact waiting writes leave 99.4% (r4495, r4440). Qwen's matrix versus waiting-vector split remains unresolved (r5253). Stochastic rounding destroys Qwen's low-width performance. Periodic encoding improves fidelity but costs six maths points. These results support persistent, direction-dependent error, with its location varying by architecture. They undermine universal unbiased rounding and the assumption that lower KL guarantees more answers.

W4 alone gives KOR logic 54.1% correct, 91.6% ended and only 14.1% correct at 16K. That establishes substantial difficulty even without cache compression. It assigns no causal share to either cache.

### Proposed mechanism

Write the represented state as \(M+UV^\top\), where the eight columns are the existing PW pairs. After the ordinary transition and eviction, let \(A\) be the historical matrix before rounding, \(Q_b(A)\) its stored version and \(R=A-Q_b(A)\).

Keep the newly stored right vector \(v\) fixed. Replace its left partner by

\[
u'=Q_{\rm FP8}\left(u+\frac{Rv}{v^\top v}\right).
\]

Skip zero vectors. Keep the ordinary encoding whenever its reconstructed total state has smaller squared Frobenius error. Use decoded FP8 partners in that comparison.

This is the least-squares correction along an already allocated direction. Before FP8 rounding it removes \(\|Rv\|^2/\|v\|^2\) of squared error. It needs one matrix-vector product, reductions and transient registers, zero additional persistent bytes. The corrected pair follows normal PW propagation and eviction.

For each legal head reduction, replay both encodings from the same compressed calibration prefix. Price the change in accumulated squared downstream log-probability perturbation divided by actual freed bytes, including the correction's eventual eviction. Select the cheaper encoding and reduction. Retain the existing KV price. This predicts that identical widths can have different costs depending on the residual captured by their live writes.

### One first test

Use the existing eight held-out calibration histories per model, Qwen and Falcon-H1R, their actual .50 schedules and identical KV paths. Replay four arms:

1. Plain nearest PW.
2. Correction at every matrix encoding.
3. Correction only when width falls.
4. Every-write correction using the oldest surviving pair instead.

Measure paired downstream KL against exact state, captured residual energy, error after eviction and throughput. Freeze the existing owed-35 threshold of a ratio ≤0.90 with the paired 95% upper endpoint below one.

The proposed mechanism predicts arm 2 beats 1 and 4, with improvement surviving eviction. A transition-specific cause predicts 3 recovers most of 2's gain. Equal performance of 2 and 4 rejects special alignment with new writes. No qualifying improvement retires this correction. An uncertain result gets one larger replay, then parks.

Answer gain **M = 3 points, U unknown**. No existing result bounds this representation change. This replay is its smallest mechanism test. A pass requires fresh paired MATH, ZebraLogic and KOR logic answers, counters separately, measured peak and throughput before adoption. Compare against uniform encoding choices and GGA with the same repair.

### Priorities and prior work

Complete owed 25's matched-prefix requirement within the replay. Owed 2, 43, 49, 52 and conditional 89 precede corresponding performance claims. Owed 35's Falcon waiting-format branch has lost its reason. Defer 26, 44, 58, 76 and 83 where their triggering conditions do not apply.

[GGA+PW](https://arxiv.org/abs/2610.39931) is already the strongest working head-order control. [PACE](https://arxiv.org/abs/2610.29545) changes rounding frequency. [LRB](https://arxiv.org/html/2610.15709v1) buffers small updates separately. [Shin](https://arxiv.org/abs/2611.38968) uses error feedback. None establishes this projection into an occupied PW pair under falling widths. Keep [PM-KVQ](https://arxiv.org/abs/2505.18610) with sensitivity allocation and on-demand cutting as the strong practical comparison. Its implementation audit remains outstanding.

Requirements:
- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve the fixed cap and progressive joint reductions.
- 2026-12-26 — “출력을 끝내지 못한다 자체로 어떤 score 나 탐색 방법을 만드는 건 좀 휴리스틱할 수 잇음 물론 그게 중요한 원인일 순 있겠지만 어떤 근본적이고 수학적인 모델링 같은게 제얀되어야 함” — Derive the correction and score from recurrent error.
- 2026-12-27 — “아 그래서 8비트 pw를 상한으로 두고 하라 했잖아 16비트는 안좋다는 걸 너도 잘알잖아” — Retain the existing storage ceiling.
- 2026-12-29 — “토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까” — Keep decisions at head level.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Test both the encoding and its allocation value.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Require cross-architecture evidence.
- 2027-01-01 — “GGA+PW + KV 고정 배분 는 재지 마셈” — No new fixed-split runs.
- 2027-01-01 — “80%까지는 당장 재지 말고, 점수 부분에서 gap 이 없나?” — Keep .50 and .60 and identify the unresolved scoring opportunity.
- 2027-01-01 — “W4만 적용하고 상태와 KV는 원본 그대로 둔 기준 행을 수학·퍼즐에서 재도 될까요?  <- 왜 믈어보는 거지? 그리고 아직도 태스크는 수학 퍼즐이 다인가? 저번에 설정하지 않았나 ?” — Include KOR logic in the main verdict.
- 2027-01-01 — “w4로 잰다고 크게 달라지나? 왜 score 나 state dynamic mixed precision quant에 대한 근본적인 원인 해결책에 대흔 프로세스를 안밟지?” — Separate the W4 reference from the proposed causal intervention and its rejection criteria.