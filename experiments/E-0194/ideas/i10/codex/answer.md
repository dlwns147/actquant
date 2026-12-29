## Recommendation

Learn the **error of X’s prediction on the plans that compete with X**, then optimize the cumulative KL of an irreversible queue. Spend the measurements on resolving choices between competing allocations at equal memory.

### 1. What is going wrong?

Three explanations compete.

- **Wrong scale.** X underestimates intermediate damage by \(7.8/4.9=1.59\) and late damage by \(25/19=1.32\). A common correction could improve prediction without changing any allocation.
- **Wrong relative prices.** The quadratic approximation exaggerates large errors differently across heads and widths. Fact 6 supports this, although on one text. This predicts reproducible KL improvements from exchanging cuts at equal bytes.
- **Selection bias.** Minimizing a noisy predictor selects its most optimistic mistakes. This predicts larger prediction errors on optimizer-selected plans than on held-out random plans, and shrinking errors after measuring those selections.

The last two together best explain steps 236–243. The fitted predictor ranked unseen sets well, yet its allocations cost 339% more KL at 2 MB freed and 29% less at 8 MB. **There is evidence for conditional improvement, but no evidence yet that it survives integration over the queue.**

### 2. Predictor

For plan \(p\), let \(x_{hw}(p)\) indicate the selected width and \(c_{hw}\) be X’s existing calibration price relative to the starting width. Define

\[
C(p)=\sum_{hw}x_{hw}c_{hw},\qquad
f(p)=C(p)+\phi(p)^\top\beta+g(p).
\]

Here \(f\) predicts measured forward KL per token. For each of the eight nonstarting type-width combinations (four state, two K, two V), include in \(\phi\) the sum of selected prices and their squares. The latter captures failure of the quadratic approximation on expensive choices. Give coefficients independent zero-mean Gaussian priors after standardizing columns.

Use a Gaussian-process residual with kernel

\[
k(p,q)=\tau^2\exp[-\|z(p)-z(q)\|^2/(2\ell^2)],
\quad z_{hw}=x_{hw}\sqrt{c_{hw}}.
\]

This shares information between plans in proportion to the predicted damage they exchange. X is the prior mean. Estimate coefficient variance, \(\tau,\ell\) and observation noise by marginal likelihood using paired calibration observations, including repeated conversions. Do not infer a noise standard deviation from the reported maximum discrepancy of .06.

### 3. Measurement and search

Use the existing 32 calibration texts, balanced across maths and puzzles, with identical uncut-model continuations for every comparison. Reserve 16 for independent confirmation. Keep the 40 unseen texts untouched.

**Initialization.** At every actual memory-pressure event of N4 .50, construct X’s plan, the pending repriced queue’s plan and alternatives obtained by exchanging an accepted cut for a rejected cut, restoring feasibility with X’s rule. Include the earlier fitted queue as a deliberately difficult example. Select 64 distinct plans by greedy maximum conditional kernel variance, starting with X’s halfway and terminal plans. Measure each on the same 16 fitting texts using the 2,048-token conversion harness.

**Path objective.** Simulate exact packed bytes, including PW and residual KV. Start at S8/K4/V4. For successive feasible plans \(p_j\) held for \(d_j\) tokens, minimize

\[
J(P)=\sum_j d_j f(p_j),\qquad
s^2(P-X)=a^\top\Sigma a,
\]

where \(a\) contains signed dwell times of both paths and \(\Sigma\) is their joint posterior covariance. Fact 3 motivates this integration. Verify it against real gradual replays because a frozen halfway plan cannot establish history independence elsewhere.

Search by relocating individual downward transitions in X’s order, preserving each unit’s precedence, recomputing memory-triggered execution, and accepting the best improving relocation until none remains. Optimize the posterior 95th percentile of \(J(P)-J(X)\). Include X itself. For exploration, optimize posterior function draws separately.

**Repeat four rounds.** Each round select 64 new plans from these proposed paths by maximum expected reduction in variance of their integrated differences from X, measure, and refit. Replay the conservative winner as an actual queue each round. The 64-plan batch and four rounds are compute allocations, yielding 320 plans and approximately 14.2 GPU-hours for fitting-window measurements.

### 4. First decision and forecast

Before that campaign, run **16 initial plans plus two rounds of 16**, on eight fitting texts, then replay X, the one-shot winner and the refitted winner on eight separate calibration texts. This leaves substantial room within three GPU-hours at the quoted window throughput. Record selected-plan prediction errors before refitting.

Stop this design if the paired 95% upper bound on refitted improvement is below 3%, the existing repricing hurdle. Otherwise compare against repricing and one-shot fitting at matched measurement cost. Final acceptance remains ≥10% lower summed KL at .50, paired interval excluding zero, no increase at .60, then fresh accuracy.

**Expected gain is unknown.** Step 240b’s 15.9% terminal improvement establishes a reason to test, not a forecast. Step 235 covered eight puzzle head sets. Accuracy transfer remains open.

[AMQ §3.5](https://arxiv.org/pdf/2509.12019) already fits, searches, measures and refits static weight allocations. [PM-KVQ](https://arxiv.org/pdf/2505.18610) progressively compresses KV. The unresolved question is whether uncertainty in **integrated differences between feasible joint paths** identifies better measurements and prevents optimizer-induced errors.

Requirements:
- 12-30 05:47 “배분 전체 점수가 효과가 있나? 그럼뭐 예측기를 쓰면 되는데 actquant 처럼” — whole-plan prediction, measured selections and repeated refitting.
- 12-30 05:47 “이전 score 관련 실험들과 관련 연구들을 참고해서 근본적인 gap, solution 에 대한 프로세스 밟아봐” — competing causes, prior failures, published precedents and falsification test.
- 12-29 17:00 “기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지” — improvement over X decides adoption. This supersedes the earlier novelty requirement.
- 12-29 23:41 “토큰 단위는 지금 규려할게 아니라니까” — no token-specific allocation.
- 12-29 15:2x “망각이 긴 출력 태스크에서 의미가 있으면 고려해도 됨” — later conditional permission supersedes blanket exclusion. No forgetting intervention is needed here.
- 12-28 08:54 “독립 여부는 이미 그전 결과가 있다고” — no renewed independence study.
- 12-28 07:49 “더 낮출수 없으면 끝내야 하지않나” — terminate at exhausted precision and memory.
- 12-27 19:35 “state 쪽은 head 단위면서 kv 는 헤드단위로 안하나?” — individual state heads and K/V heads.
- 12-27 03:23 “애초에 우리 kv 탐색공간은 2 3 4 이지 않나” — retain K/V 4→3→2.
- 12-27 02:4x “8비트 pw를 상한으로 두고 하라 했잖아” — retain S8+PW upper bound and existing codec.
- 12-26 02:44 “출력을 끝내지 못한다 자체로 어떤 score 나 탐색 방법을 만드는 건 좀 휴리스틱할 수 잇음” — no completion-based objective.
- 12-24 02:20 “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당” — jointly optimize irreversible paths under exact memory constraints.
- G-89 “정답률 자체를 쓰면 벤치마크에 너무 종속적이 잖아” — calibration uses logits without correctness labels.
- G-85 “모델링을 했으면 예측이 잘되는지를 확인을 해야지” — prospective selected-plan and real-queue validation.