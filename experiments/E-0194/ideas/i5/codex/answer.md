## What X may be getting wrong

**X prices the error of storing a key without establishing whether the recurrent state will still produce a query that can retrieve it.** This is the first possibility I would test at .50. The evidence establishes a retrieval problem, but has yet to establish this cause.

Three explanations compete.

- **Wrong overall exchange rate between state and KV.** Multiplying KV prices by .25, 4 or 8 gives 62.2, 60.4 or 58.3% against X’s 63.3%. Protecting KV indiscriminately sacrifices the state needed to continue writing lines. These results weaken this explanation, although they leave separate 4→3 and 3→2 errors open.
- **Wrong intrinsic ordering of KV heads.** Shuffling costs 1.6 and 2.6 points at .50 and .60. X already captures useful ordering. Moreover, the seven heads selected by individual interventions on other texts performed worse than X’s seven (step 274).
- **Wrong conditioning of KV prices.** At X’s late state, retaining all keys at three bits leaves .25 of recall KL, versus .75 for values at identical bytes. Yet individual effects sum to six times the whole. A potentially important missing variable is the query produced after recurrent degradation. The same key error can displace a selected record or leave its selection unchanged depending on that query.

The third explanation has the most interesting unresolved prediction. **Replacing degraded queries with clean queries should change which equal-byte KV decisions are preferable.** Key sensitivity alone predicts that protecting keys helps even with clean queries. The measurements so far cannot distinguish these accounts. Earlier near-zero aggregate state–KV cross terms count against the third explanation.

## The cheapest decisive intervention

Use complete, independent calibration generations, replayed under X at .50. Save the attention inputs from X and the paired 8-bit PW, four-bit KV reference on identical text. Use all attention reads, without selecting token positions.

At each attention layer, hold the stored keys and values fixed. Substitute either the actual query \(q_X\) or the reference query \(q_R\). For every legal single-head cut \(c\), recompute

\[
A(q,K,V)=\operatorname{softmax}(qK^\top/\sqrt d)V,
\qquad
D_c(q)=g^\top W_O[A(q,K_c,V_c)-A(q,K,V)].
\]

Here \(g\) is the downstream log-probability gradient at the attention residual, shared between the two interventions. Include every query head sharing the cut KV head and the actual deployed attention gate. Use the packed codec’s actual requantization path.

The proposed price is \(P_c=\max(\overline I_c,\overline S_c^2{}_{\rm sample})/2\), using X’s existing estimators with the finite read perturbation \(D_c(q_X)\) replacing its local linear perturbation. Specifically, retain X’s mean of squared samples, rather than squaring the sample mean. Keep X’s state prices, calibration horizon and least-cost-per-freed-byte queue.

First isolate the decision by preserving X’s state schedule and KV cut times. At each KV slot choose the cheapest eligible cut of the same width transition. Compare the actual-query rule, reference-query rule, X and the simple keys-last rule. All have identical byte trajectories. If X already evaluates finite attention changes, only the query-conditioning difference deserves testing.

**Kill criterion.** On held-out complete calibration texts, reject the mechanism if the actual-query ordering does not reduce measured downstream perturbation relative to both reference-query ordering and X. If the orders coincide, stop before generation. Budget the probe below three GPU-hours by reusing recorded activations and gradients, with a timed smoke measurement first.

Only after this passes, release the fixed schedule and compare the joint queue prospectively at .50 and .60 against X and PM-KVQ with GGA+PW @4/5/6 and eight-bit state, at equal measured peak. Judge paired line accuracy, omitted lines, recall errors and ordinary long-generation accuracy separately.

## Expected size and prior work

The gain is **unknown**. The .50 deficit to uncut counters is 7.3 points, with excess recall errors rising from 1.0 to 4.3 per hundred accesses. Neither is an attainable-gain estimate. At .60 X already matches uncut mean accuracy. On maths and puzzles the observed within-wall opportunity is approximately 0–2 points. No ordering changes the minimum-width wall.

[Quantize What Counts](https://aclanthology.org/2026.findings-acl.1314/) already motivates protecting keys. [OptR](https://arxiv.org/abs/2608.02691) already optimizes complete attention-output distortion. [PM-KVQ](https://arxiv.org/abs/2505.18610) already lowers precision progressively. [Shin’s joint study](https://arxiv.org/abs/2611.38968) reports weak interaction between the memories. The project’s G-0178 also closes exact softmax reweighting as a standalone contribution.

What remains testable is whether **the history of recurrent precision changes the preferred next KV cut**. Static state widths lack that changing history, and KV-only allocation cannot control it. If the intervention fails, retain X. The current evidence supplies no bound closing the entire head-level search space.

Requirements:
- G-31, “weight 는 그냥 최대한 최적으로 설정한 뒤에” — retain fixed W4.
- G-85, “예측이 잘되는지를 확인을 해야지” — require prospective predictive validation.
- G-89, “정답률 자체를 쓰면 벤치마크에 너무 종속적이잖아” — accuracy only judges locked policies.
- G-99, “긴출력에 집중” — test long generation.
- 12-24 02:20, “state / kv cache 를 동적으로 최적으로 줄이는” — one irreversible joint queue.
- 12-26 02:44, “출력을 끝내지 못한다 자체로 어떤 score 나 탐색 방법을 만드는 건 좀 휴리스틱” — no termination score.
- 12-27 02:4x, “8비트 pw를 상한으로” — preserve eight-bit PW start.
- 12-27 03:23, “kv 탐색공간은 2 3 4” — preserve four-bit start and both transitions.
- 12-27 19:35, “kv 는 헤드단위로 안하나?” — individual K and V decisions.
- 12-28 08:54, “독립 여부는 이미 그전 결과가 있다고” — test decision reversals without repeating aggregate independence analysis.
- 12-29 15:2x, “망각이 긴 출력 태스크에서 의미가 있으면 고려해도 됨” — conditional permission supersedes blanket exclusion. No added forgetting proposed without general evidence.
- 12-29 17:00, “더 나은 점수, 방법, 해결책을 찾는게 목표” — require improvement over X.
- 12-29 17:0x, “50%가 잇는데” — use .50 and .60.
- 12-29 17:0x, “GGAPW 4/6 + PMKVQ랑도 재고있지?” — retain named comparisons.
- 12-29 23:41, “토큰 단위는 지금 규려할게 아니라니까” — no position allocation or position-level ceiling test.