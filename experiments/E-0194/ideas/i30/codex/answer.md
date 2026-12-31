## Decision

Use **GGA+PW’s published head cost inside our joint allocator**. Retire the stored-path head score as the default. Keep nearest rounding, PW and rounding at every write. The next question is why the published cost wins under the actual deployment conditions.

The user wants an effective, efficient rule for deciding which state or KV precision to surrender as generation consumes a fixed memory budget. A better benchmark result from simply allowing state compression does not establish that our particular rule is responsible.

## What the results establish

At .50, Og beats Op by 3.75 points pooled over 8K and 16K, with a 95% interval of [0.9, 6.6]. Op leaves 4.4 points more answers unfinished. At 8K, both arms are 97.5% correct on answers both finish. The difference emerges principally between 9,682 and 11,391 generated tokens (`pool383.txt`). This establishes a completion effect. It does not establish which heads cause it or whether solving improves.

The apparent KL contradiction remains untested. The favorable KL result used rounding once every nine writes. The answer comparison used every write. In `results.jsonl`, r4999 measures a nearest-rounding KL ratio of .41 between these regimes. Moreover, r5073 finds enormous errors in the first-order rounding prediction at 2 and 3 bits under every-write rounding. These results make a change in the ordering plausible.

There is another important qualification. `mk383.py` gives Og Op’s KV schedule and state-byte targets, allowing discrete undershoot. It changes both head identity and width counts. It does not demonstrate that GGA’s cost can directly replace our state price in a common numerical comparison with KV.

## Competing explanations

My leading explanation is that repeated rounding changes the cost of preserving slow updates. A small decay or write can repeatedly disappear on the stored grid. The squared local prediction can then miss a persistent directional error. Op exposes 121 slow heads to three bits or less near the 8K limit, versus 42 for Og. The timing agrees with the completion difference.

Two rivals remain credible.

- Early-layer damage accumulates long before the answers separate. Op spends roughly twice as many head-tokens at two bits in layers 0–4. This predicts damage already visible before the late slow-head cuts.
- Even correctly measured average KL rewards fidelity on supplied tokens while generation depends on the direction of a few consequential errors. This predicts an Op KL advantage even under the actual codec.

The larger early-layer exposure difference at 16K accompanies a smaller answer difference. That weakens a simple cumulative exposure explanation. Earlier slow-head experiments also changed completion and correctness in opposite directions across tasks. A blanket slow-head protection rule is unjustified.

## One test first

**Run the matched KL crossover before another answer experiment.** Use Qwen3.5-4B W4, step 383’s 8K .50 schedules, the eight held-out natural puzzle texts of r4252, identical batch layout and exact-reference logits. Replay four arms crossing Op/Og with every-write/once-per-nine rounding. Use plain nearest + PW throughout, identical KV schedules and prompt handling. Preserve the recorded cuts. Verify the byte ledger and duplicate replay before interpreting differences.

For each write period compute the ratio \(R=\sum KL_{\rm Og}/\sum KL_{\rm Op}\), against the same exact reference over identical tokens. Report cumulative differences by cut, including the last 1,500 tokens from owed 69 where coverage permits. Bootstrap whole paired texts 10,000 times as in `pool383.py`.

- If every-write \(R<1\) and nine-write \(R>1\), both intervals excluding one, the codec reverses the ranking. Measure disputed cuts from the same already-lowered prefix next, as owed 25 requires.
- If every-write \(R>1\) with its interval above one, reject codec reversal. Run owed 69’s equal-byte answer crossover separating early-layer exposure from late slow-head exposure. Preserve whole irreversible width trajectories and width counts by exchanging trajectories between heads.
- If unresolved, double the independent texts once, then park the explanation. If the nine-write advantage itself disappears, investigate the changed codec and reference before attributing reversal to write frequency.

This is a cause test. The gain threshold remains **M = 3 accuracy points**, from step 383. **U above Og is unknown.** The earlier .60 comparisons cannot bound it. Before building a replacement, measure the paired oracle over the crossover arms, counting every Og failure rescued by any arm, divided by all items. An upper bound below three closes that family only.

## What remains ours

Keep the joint decision over irreversible cuts whose freed bytes change differently with length. Retain Op’s state-versus-KV schedule and use `mkw322.gga_queue()` to fill each state target. Its marginal cost is Eq. 8’s increment divided by actual freed bytes along each head’s lower convex hull.

The independent value of that exchange rule remains unproven. The 03:04 decision to leave Qwen if our score failed has lost its reason. Og shows measurable room there. Defer new rounding predictors, additional baseline variants and architecture expansion. Owed 61 remains necessary for head-only attribution. Owed 43 and 52 govern baseline claims. The .50 PM-KVQ program is infeasible and falls back to two bits throughout. Its strongest measured fixed-state combination, GGA+PW @5, is already included.

[GGA+PW](https://arxiv.org/html/2610.39931v1) supplies the head cost. [PM-KVQ](https://arxiv.org/html/2505.18610v1) progressively shrinks KV. [Joint quantization](https://arxiv.org/html/2611.38968v1) uses uniform width pairs. [Cannot Forget, Cannot Stop](https://arxiv.org/html/2612.29580v1) already demonstrates slow-head rounding stalls. None establishes our dynamic exchange rule’s incremental accuracy at matched peak memory.

Requirements:
- 2026-12-24 “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Retain dynamic joint allocation under a fixed cap.
- 2026-12-28 “우리만의 기여점을 계속 찾아서 테스트 해야함 지금 성능 개선 폭 자체는 기존 방법들이 utilization 을 잘못하는 거임” — Separate the exchange rule’s contribution from improved memory utilization.
- 2026-12-29 “기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지” — Adopt the stronger published head cost.
- 2026-12-29 “토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까” — Keep allocation at head granularity.
- 2026-12-30 “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Preserve both research objectives and withdraw unsupported claims.
- 2026-12-31 “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Require cross-architecture confirmation before generalizing.
- 2027-01-01 “GGA+PW + KV 고정 배분 는 재지 마셈” — No further fixed-KV GGA+PW runs.