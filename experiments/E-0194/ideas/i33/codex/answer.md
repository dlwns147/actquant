## Recommendation

Reopen contribution 2. First establish whether reducing the frequency of state rounding still delays puzzle endings in the corrected engine. If it does, test whether **the point at which a head loses precision should also change how often its state is rounded**.

### What the evidence establishes

The goal is better long-generation accuracy as KV grows and state widths fall under a fixed measured memory cap, with weights fixed at W4. The user doubts that better memory utilization alone constitutes a better score, or that shortening puzzles demonstrates better reasoning.

Step 399b finally isolates a substantial loss. On Qwen counters, rounding the 8-bit matrix every write scores 46.0%, rounding once in nine scores 49.5%, and removing compression scores 50.2%. The write rule recovers 3.50 points [1.77, 5.27], including 1.98 [0.16, 3.79] on lines both arms wrote.

The strongest demonstrated allocation mechanism is delaying KV cuts, worth 2.68 points on Qwen and 4.30 on Falcon-H1R. Our KV ranking beats permutation but failed independent confirmation against plain layer order. The falling state earns reach. Its independent content gain remains unproved.

### Cause and competing explanations

Each matrix rounding injects error that subsequent recurrent updates propagate. With transition \(A_t\), the error follows \(e_t=A_te_{t-1}+r_t\). Accumulating updates before rounding reduces the number of injections. The fixed-width KL ratios of 2.97, 3.28 and 6.45 at 8, 6 and 4 bits support this account. Stochastic rounding of stalled entries made Qwen worse (r5149).

There are three explanations for the apparent conflict with puzzle accuracy.

- **Implementation differences.** The corrected once-in-nine arm retains its content gain and loses fewer than three puzzle completion points.
- **Useful forgetting.** Repeated rounding helps leave a solved puzzle. The completion deficit persists even before widths fall. Earlier same-prefix experiments (r123) establish that changing retention can affect closing after an answer exists.
- **Interaction with falling widths.** The deficit emerges predominantly after precision cuts. Changing the write rule there can preserve earlier recall and restore closing.

Accumulated rounding damage has the strongest evidence. Which explanation accounts for endings remains open. The January 1 decision at 02:07 to retire the answer test relied on obsolete comparisons.

### One test first

Run the corrected Og driver on Qwen3.5-4B, 8K at .60, the previous adverse cell, using its 200 main items × two seeds and the 100 counter texts. Freeze Og’s per-request cut schedule, exact prompt pass, nearest rounding, eight FP8 update slots, batch layout and sampling streams. Disable correction and dither.

- **A** merges the oldest update each write once full.
- **B** folds eight pending updates plus the incoming ninth together, rounding once, then empties the buffer.

Use identical width-transition handling in both arms. Record matrix rewrites, first state cut, closing token, correctness, recall slips and measured peak including temporary storage. Report cumulative puzzle completions before and after the first state cut, using all prompts as denominator.

Use paired prompt-bootstrap 95% intervals. M is 1.9 counter points from step 399 and three puzzle completion points from the earlier answer decision threshold. U for dynamic content recovery is **unknown**. The 4.21-point static gap is no ceiling under falling widths. This comparison measures the simplest remedy first.

- Adopt B as the reference if counter gain reaches 1.9 with lower bound above zero and puzzle completion and accuracy lower bounds exceed −3 points.
- Kill B as a general replacement if either puzzle upper bound falls below −3 or the counter gain upper bound falls below 1.9.
- Otherwise repeat once with fresh items, then park unresolved contrasts.

If the deficit appears after narrowing, test a per-head transition. Use B until that head’s first width reduction, fold pending updates directly into the new width once, then use A thereafter. Compare with both uniform rules and the reverse transition. The first reduction supplies the boundary without tuning. If the deficit precedes cuts, abandon that boundary and investigate retention on matched solved prefixes.

### Prior work and outstanding obligations

[ReplaySSM](https://arxiv.org/abs/2610.13778) and [DeltaLog](https://arxiv.org/abs/2608.15533) already defer materialization. [GGA+PW](https://arxiv.org/abs/2610.39931) supplies the head allocation and sliding writes. [Lost in Rounding](https://arxiv.org/abs/2611.12127) already connects rounding with reasoning length. The candidate contribution is coupling write frequency to falling head widths at constant storage, conditional on beating uniform deferral.

Keep [PM-KVQ](https://arxiv.org/abs/2505.18610) with GGA+PW @5, competitive throughout .60. Complete owed 81 before interpreting cut losses and owed 2 before claiming equal peak. Original-code checks 43/49/52 precede published-baseline claims. Owed 75/77 can proceed separately on Falcon. Owed 25 and further head-price work need not precede this test. The old rounding predictor has lost its rationale on Qwen.

May the existing PM-KVQ comparison arms also receive the winning write rule once, to separate codec gains from allocation gains?

Requirements:

- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve the dynamic joint schedule and measure peak memory.
- 2026-12-29 — “망각이 일반적으로 효과가 있으면 고려해도 되지 그게 이번태스크에만 들어맞는 역할이면 크게 의미가 없고” — Test recall and puzzle termination separately.
- 2026-12-29 — “당연히 그에대한 trade off도 고려해야하고” — Require a completion and accuracy safeguard.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Isolate a potential dynamic state codec and distinguish it from existing methods.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Require replication on Falcon-H1R before generalizing.
- 2026-12-31 — “상태 반올림: 우리는 9번 쓸 때 1번, 비교 대상은 매번 <- 이건 뭐에 맞춰서 하는게 맞지?” — Compare both rules under identical conditions and seek approval for matched rival runs.
- 2027-01-01 — “GGA+PW + KV 고정 배분 는 재지 마셈” — Exclude the fixed-split arm.