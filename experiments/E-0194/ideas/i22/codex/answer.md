## Recommendation

Keep the stored-path replay. Replace its small-error approximation with a **finite-change score that follows the actual stored error through the network**. First establish whether this changes which heads deserve memory. Judge answers next on Falcon-H1R-7B ZebraLogic at the existing 50% cap, subject to the qualification below.

### What the evidence establishes

The goal is a single, efficient rule for reducing state-head and KV-head precision as generation consumes a fixed memory budget. Its value must appear in long-output answers across hybrid architectures.

The stored-path score (SP) already improves on GGA’s head selection at matched state bytes. Its measured KL ratios are .756 and .902 on Qwen, and .779, .893 and .881 on Nemotron. The earlier conclusion that head selection had exhausted its potential was premature.

But better KL has not established better answers. On Nemotron, PM-KVQ with four-bit GGA+PW answered 37.7% correctly despite exhausting memory on 21.1% of samples (r4216). On Qwen, releasing slots late gained 3.8 points entirely through reaching more answers (r4075). On counters it gained only .45 points despite 5.9 points separating the original queue from uncompressed generation (r4072).

### Cause

SP correctly reconstructs the recurrent error but assumes the downstream network responds linearly throughout that displacement. Falcon’s earliest layers concentrate the predicted damage. A small displacement there can change downstream gates, normalization and attention, after which the original derivative ceases to describe the response.

This is the leading explanation, with two unresolved rivals.

- **Downstream saturation.** Along an unchanged error direction, KL divided by squared displacement should fall as displacement grows, even for one head.
- **Interactions between heads.** Individual heads should remain approximately quadratic while simultaneous perturbations cost much less than their isolated effects predict.
- **Changed rounding dynamics.** The apparent saturation should diminish when the stored error is held fixed. r4275 scaled each write inside the recurrence, changing subsequent rounding errors. Its 13.5 nats at .03 versus 118.8 at full strength cannot distinguish these explanations.

Tiny-R’s accurate forecasts despite the same architecture argue against an architecture-specific correction.

### One test first

Use the existing eight unseen Falcon calibration-test texts, FP32, 3,072 tokens, four-bit state, exact KV, eight pending writes. On each text save the exact-input replay’s read displacement \(d_{ht}=C_t(S^{stored}_{ht}-S^{exact}_{ht})\). Inject it **after** the recurrent read, leaving the recurrence untouched.

Test the highest-SP head, the remaining heads together and all heads together, each at displacement multipliers 0, .03, .1, .3 and 1 from r4275. Recompute downstream operations normally. Include the actual four-bit codec endpoint to check whether fixed injection represents the deployed error.

For each group measure \(D(a)=KL(p_0\|p_a)\), summed over tokens. Compare \(D(1)\) with \(100D(.1)\), and the joint endpoint with the sum of the two isolated endpoints.

Use the existing factor-two forecast tolerance. If the isolated dominant head’s ratio is below .5 across both natural and counter texts, pursue finite-change pricing. If isolated ratios pass but the joint ratio falls below .5, pursue conditional marginal prices at the already-lowered prefix. If neither fails, investigate rounding dynamics. If injected and actual endpoints disagree beyond factor two, repair the intervention before drawing conclusions.

### The score if saturation survives

For each candidate width, inject all corresponding stored displacements along the same path. Price head \(h\) by

\[
c_h=\int_0^1\sum_t d_{ht}^{T}
\nabla_{r_{ht}}D(a)\,da .
\]

Use eight midpoint evaluations, replacing SP’s eight sampled backward passes. Check numerical completeness against the measured endpoint since the chain rule gives \(\sum_h c_h=D(1)\). Preserve signed contributions. Use successive width-cost differences per freed byte in the existing queue. Test against SP, SP with a single whole-state rescaling, GGA and folds squared separately. A common rescaling cannot repair head order.

**M** is 10% lower real-queue KL against the strongest rival, then three accuracy points with a positive paired lower confidence bound, following the existing gates. **U is unknown.** Before building the full allocator, measure competing cuts from identical lowered prefixes on SP/GGA disagreements (owed 25). An oracle over those alternatives bounds that restricted choice only. If its upper bound is below M, retire that lever. If inconclusive, expand once and then park it.

### Answers and prior work

Falcon ZebraLogic has 70.6% correct and median length 9,823, but only 78% finish. The previous decision to proceed silently past the 85% gate was wrong. Keep every item, report completion and correctness separately, and compare uncompressed, SP, GGA order, static and PM-KVQ with GGA+PW 4/5/6 at identical limits. Establish room first. Nemotron’s confidence intervals do not prove a zero ceiling. Keep Qwen counters as the independent content test.

[​SaturQ](https://arxiv.org/abs/2607.12266) already uses path attribution for quantization saturation. [GGA+PW](https://arxiv.org/abs/2610.39931) prices recurrent writes. The open distinction is actual recursive storage error under changing widths and joint KV allocation. [MultiAlloc](https://arxiv.org/abs/2610.18642) deserves a later comparison because its token-preservation actions exceed current scope. Owed 22 remains before novelty claims. Owed 27 belongs in queue comparisons. Physical reuse and measured peak remain prerequisites for deployment claims. Defer rotation, slot search and Nemotron KOR.

**Question for the user**

May Falcon ZebraLogic serve as a declared exception to the 85% completion gate, with unfinished answers counted as wrong?

Requirements:

- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve the fixed-cap dynamic joint queue.
- 2026-12-28 — “그니까 정답률에 대한 근본적인 분석을 반영해서 해결책을 제안해야지 accuracy 만 보는게 아니라 토큰 로짓 등 모든 걸 고려해서” — Test the causal response of logits to stored errors before changing the score.
- 2026-12-29 — “토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까” — Keep head-level decisions.
- 2026-12-29 — “GGAPW 4/6 + PMKVQ랑도 재고있지?” — Include both fixed-state widths and the competitive five-bit arm.
- 2026-12-30 — “뭘하고 잇지? 왜 수학에만 집중하지? 망각이 일반적으로 긴 출력에 중요한지 분석하지 않았나?” — Retain a separate long-output content evaluation.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Separate score, codec and search gains under matched memory.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Require a shared mechanism across recurrent architectures.
- 2026-12-31 — “그니까 왜 아직도 점수에 기존 방법보다 더나은 방법을 못찾는 거지?” — Identify where SP already beats GGA and test whether finite changes improve the remaining decisions.