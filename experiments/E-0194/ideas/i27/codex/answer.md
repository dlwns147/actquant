## Recommendation

Test whether the **choice of which state heads lose bits improves generated answers after the rounding problem has been repaired**. Falcon-H1R-7B is the best place to decide this. Keep the published baseline repairs running alongside it.

The user wants a defensible contribution to dynamic joint allocation and state quantization under a fixed memory limit. A competitor wasting memory, a published rounding trick, or a task-specific way of ending reasoning early cannot establish that contribution.

## What the evidence establishes

HX1017 mostly helped the model finish. In `results.jsonl`, r17, HX1017 beat DB7 by 17 points naturally, but only 0.4 points when both were forced to answer at 14,336 tokens. At 4,096 tokens the forced-answer difference was still 8.3 points. Earlier access to an answer remains plausible.

The 22 heads in r30–31 doubled the tendency to stop without improving the probability of retrieving the answer. Yet the strongest individual head failed in generation (r47). More importantly, lowering the other 347 heads improved maths by 19.5 points and destroyed puzzles by 50.5 points (r3231). There is no demonstrated universal list of heads that may safely forget.

The newer results change the question again.

- Qwen's 4K .50 lead over the five-bit rival comes entirely from reaching further. At .60 it trails by two points. At 8K .50 the within-reach advantage is unresolved.
- Falcon's earlier answer comparison was compromised. All 109 puzzle pairs diverged before their allocations differed (r4369).
- Falcon's stochastic rounding nearly halves queue KL. Choosing rounding separately per head adds nothing demonstrated. Nemotron reverses the preference at four and three bits.

One important omission from the summary is in `code/mk363q.py`. **The reported .775 head-order ratio uses the discarded per-head rounding policy**, whereas the retained policy is stochastic everywhere. The surviving allocator has never passed that particular comparison.

## Competing explanations

For stored error \(e_t=A_te_{t-1}+r_t\), the squared error of a later read contains cross terms between propagated rounding errors. Nearest rounding can make these reinforce. Falcon's random-sign and fresh-state controls strongly support this explanation, provisionally pending owed 48.

Three accounts remain.

1. Head ranking mainly identifies heads damaged by nearest rounding. Under stochastic rounding the ranking advantage disappears.
2. Head ranking also captures genuine differences in the consequences of losing stored information. Its advantage survives stochastic rounding and changes correct answers at identical reach.
3. The ranking improves fixed-text predictions while generation remains governed by stopping and sampling. KL improves but answers do not.

The third is the strongest current account of the missing answer gain. The first has not received its clean test.

## One test first

Run a paired Falcon-H1R-7B ZebraLogic experiment at .50, 16,384 tokens, using the 109 step-328 puzzles excluding calibration overlap, initially one seed. Limit the pilot to three GPU-hours.

Use the exact prompt, FP8 pending writes, one matrix fold per nine writes, stochastic matrix rounding at every width, and the existing SS calibration prices. Recompute SS's schedule at this length. Compare three arms.

- **A** assigns SS's width transitions using stored-path costs.
- **B** assigns the identical transitions using stochastic GGA costs.
- **B′** duplicates B.

Use `mk363q.py`'s `swap` in both substantive arms, substituting `s_` and `cs` for `b_` and `cb`. Preserve every KV event and state width count. Fork one stored prefix immediately before the first differing assignment. Couple sampling and rounding randomness by item, token, layer, head and element. Any B/B′ divergence invalidates the run.

Grade every item, including early finishes and unfinished failures. Report paired correct answers, completion, wrong finishes, first exposure, measured peak and throughput. Replay the same prefixes for KL.

**M = 3 accuracy points**, inherited from the July-independent December 31 decision at 07:13. **U is unknown** for this corrected comparison. The cheapest ceiling is the percentage of all items B gets wrong after exposure. Even a perfect reassignment cannot rescue another item. Compute its upper confidence bound before expanding.

- Upper bound below three points ends head reassignment here.
- A gain of at least three with a paired 95% lower bound above zero warrants fresh puzzles and another architecture.
- KL ratio at most .90 with no resolved answer gain warrants one larger paired test, then parking if unresolved.
- No KL advantage and no answer advantage sends work to the width mix and joint split.

## What should wait

The earlier decision to run independent answer batches was wrong for attribution. Owed 30 and 33 precede this test. Owed 45's decay-mask comparison loses its immediate purpose because per-head rounding failed. Keep 43, 47, 49 and 50 for the published comparison. Step 367 establishes codec parity only. Align write frequency across arms for attribution and report original implementations separately.

[LoReS](https://arxiv.org/abs/2611.01864) already combines decay-based allocation and stochastic rounding. [Cannot Forget, Cannot Stop](https://arxiv.org/abs/2612.29580) addresses recurrent rounding and termination. Neither establishes the proposed matched dynamic reassignment result. The strongest practical comparison combines [GGA+PW](https://arxiv.org/abs/2610.39931) with [PM-KVQ](https://arxiv.org/abs/2505.18610), alongside the [joint grid](https://arxiv.org/abs/2611.38968). Their repairs take priority over further headline claims. They cannot isolate the head decision because their schedules differ.

Requirements:

- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve the fixed cap and dynamic joint schedule.
- 2026-12-28 — “우리만의 기여점을 계속 찾아서 테스트 해야함 지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임” — Match reach and bytes to isolate the proposed contribution.
- 2026-12-29 — “망각이 일반적으로 효과가 있으면 고려해도 되지 그게 이번태스크에만 들어맞는 역할이면 크게 의미가 없고” — Separate finishing from correctness and require transfer.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Evaluate allocation independently of the published rounding repair.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Use Falcon and retain Nemotron's contrary evidence.
- 2026-12-31 — “2611.38968의 상태 코드 대신 GGA+PW 코드를 씀 <- 이거 처리했나? PM-KVQ의 층별 민감도와 정수계획이 없고 전 층이 똑같이 내려감. 기록에는 있다고 잘못 적음 <- 이건 왜 안하는 거지? 상태 반올림: 우리는 9번 쓸 때 1번, 비교 대상은 매번 <- 이건 뭐에 맞춰서 하는게 맞지?” — Complete both reference repairs and match write frequency in causal comparisons.