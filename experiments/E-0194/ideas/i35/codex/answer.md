## Recommendation

Finish step 401. In parallel, **isolate the starting-code loss on Falcon-H1R in the same engine**. This is the next experiment I would spend GPU time on. The strongest finding so far is that postponing individual KV reductions preserves information on two hybrid architectures. Whether the recurrent state must also fall depends on how much useful generation its released memory buys.

### What the evidence establishes

The user wants an effective allocation method and state quantizer under a fixed memory cap, with a mechanism that generalizes across hybrids. Better utilization alone is insufficient grounds for claiming a new score.

- Delaying KV reductions earns 2.68 points on Qwen and 4.58 on Falcon at fixed state precision. The improvement survives comparison on lines both arms wrote.
- The stored-path state score loses 0.92 points on Falcon despite better KL (r5197). The apparent Qwen KV ranking win failed independent replication (r5165).
- An important exception to “lowering costs nothing” is r5193. Keeping KV at four bits gains 2.01 [0.57, 3.41] on Qwen at .50, while keeping *both* memories high gains only 1.02. The effects can cancel.
- The December 31 decision to isolate starting codes was right. The January 1 decision treating unlowered precision as an upper bound on **any** search was wrong. Lower precision can improve generation, as r3231 demonstrates. Falcon's upper endpoint also equals 1.90, which fails the strict closure rule.

### Where state must fall

For each actual prompt and cap \(B\), compute

\[
T_s=\max\{t:S_s+K_{\min}(t)+R(t)\le B\}.
\]

Use packed allocation sizes, including scales, waiting writes, exact window and temporary storage counted once. \(S_s\) is the fixed-state plan's storage, \(K_{\min}\) the two-bit cache, and \(R\) the remaining runtime allocation.

Beyond \(T_s\), state must fall to continue without eviction. Whether starting high helps is a separate question. Compare the coupled queue against every fixed-state on-demand rival in step 401, scoring separately through each rival's reach and beyond it.

Falcon buys 1,408 tokens over F4 (13,644 − 12,236), yet earns only about 0.50 points beyond F4's reach (0.06 − (−0.44), r5213). The last quarter is already almost entirely wrong. On Qwen, r5142 gives 4.56 points beyond F5's reach (8.00 − 3.44). F4 remains decisive. If the queue beats the best fixed arm, compare against exhausting KV before lowering state, with identical head orders. Otherwise retain the simpler rival for that regime.

### First test

My leading explanation on Falcon is accumulated directional matrix-rounding error. Randomizing error signs leaves .025 of excess KL and fresh rounding removes nearly all of it (r4495). However, r4419's **counter-specific** state/KV shares are .559/.530, considerably different from the pooled .948/.084. KV damage and an engine difference remain credible.

Run one matched \(2\times2\) experiment on step 400's 100 counter prompts, seeds, 80 slots and 14,336-token generation limit. Cross exact FP32 recurrent state versus existing eight-bit PW folded every ninth write with exact BF16 KV versus four-bit KV. Keep prompt handling, sampler, weights, batch arithmetic and reader identical. No lowering. Exact arms are diagnostics only. Require the compressed corner to reproduce Z0 token-for-token. Score all 720 lines, shared written lines, recall slips and quarters. Bootstrap paired prompts with simultaneous 95% intervals for both conditional effects of each memory and their interaction.

Use \(M=1.9\) percentage points from steps 399–400. **U is unknown.** The 4.72-point vLLM difference includes another engine and sample. This experiment measures recoverable starting-code loss under exact replacement before developing a codec.

- State recovery ≥1.9 with lower bound above zero predicts a useful state intervention. Run owed 84 next, published stochastic rounding in both G2 and F4 at equal measured peak.
- KV recovery meeting that rule directs work to four-bit KV storage. If only joint replacement passes, investigate the interaction.
- Both conditional upper bounds below 1.9 retire that component's exact-replacement lever. If the joint bound also falls below 1.9, investigate engine and sampling differences. Ambiguous intervals get one additional independent seed, then park.

This fulfills Falcon's part of owed 34. Owed 82 precedes attributing Qwen's gain to matrix rounding. Owed 83 applies above four arms. Owed 35's waiting-write branch has lost its reason (r4440). Keep 25 for any universal head-ranking claim and 43/49/52/85 for published comparisons.

### What to defer

[LoReS](https://arxiv.org/abs/2611.01864) already addresses accumulated rounding, and [PACE](https://arxiv.org/abs/2610.29545) buffers writes. Neither establishes when shrinking state earns useful additional output under competing KV growth. Do not adopt either universally. Qwen's ninth-write rule loses 7.25 points at 8K .50 (r5207).

[PM-KVQ](https://arxiv.org/abs/2505.18610) is included, subject to allocator verification. F4 with on-demand KV is the stronger practical control. [Downshift](https://arxiv.org/abs/2612.18060) concerns shared-pool reclamation, which the user deferred. No new ranking, forgetting heuristic or fixed-split benchmark now.

Requirements:
- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Derive the necessity of state reductions from actual memory and useful reach.
- 2026-12-27 — “아 그래서 8비트 pw를 상한으로 두고 하라 했잖아 16비트는 안좋다는 걸 너도 잘알잖아” — Keep eight-bit PW as the deployment ceiling.
- 2026-12-28 — “우리만의 기여점을 계속 찾아서 테스트 해야함 지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임” — Require comparison against on-demand KV at fixed state.
- 2026-12-29 — “기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지” — Retain the simpler method wherever it performs equally well.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Separate allocation, storage and the conditions under which dynamic state matters.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Require matched evidence across architectures before claiming a shared cause.
- 2027-01-01 — “GGA+PW + KV 고정 배분 는 재지 마셈” — Exclude further fixed-split runs.