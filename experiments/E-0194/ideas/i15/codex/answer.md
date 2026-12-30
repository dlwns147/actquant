## Recommendation

Keep X as the deployed method. **Test whether its score prices the loss of information from earlier generated text correctly when choosing between state and KV.** Recommend KOR-Bench Logic provisionally as the next published evaluation, subject to a test that it actually uses earlier reasoning.

### What the evidence establishes

The goal is better long-generation accuracy at equal measured peak memory through dynamic allocation. Finishing sooner, exploiting a rival’s unused memory and improving a surrogate alone do not establish that contribution.

There is already evidence that allocation matters. Step 295 found that gradual lowering beat using X’s final widths throughout by 22.5 points at .60 on counters. Step 269 found that shuffling state heads cost 25.9–36.8 points. Step 164 correctly ordered 91% of state–KV exchanges by KL, although a fixed staged order agreed throughout.

Three explanations remain.

- **Accumulated rounding error.** This predicts that encoding less frequently helps at unchanged widths. Steps 299–300 establish that for KL. Step 305 shows that it chiefly preserves output structure on counters. Even there, G versus X on jointly written lines was only +1.3 [−0.3, 2.9].
- **Insufficient memory.** This predicts that no rearrangement near X can recover much. Step 292 supports it at the lowest widths. Holding those widths with extra memory recovered only 18% of the uncut model’s additional correct lines.
- **The score measures the wrong consequence.** A small change in the probability of retrieving an earlier value can cause subsequent errors while changing average KL little. Step 268 found 7.8 additional recall errors per hundred distant accesses with two-bit KV. Conversely, Step 273 found that protecting KV eightfold *increased* errors by 2.2 per hundred.

The third explanation deserves testing before another method change. The evidence supports a real trade-off, but does not establish that X misprices it. Step 271b already failed to obtain a reproducibly different queue by weighting old-content demand.

### Evaluation to recommend

**KOR-Bench Logic**, thinking on, 16,384 generated tokens, official answer extraction and exact grading. Its pilot reached 95% completion, 52.5% correctness and median 6,490 tokens. Use the underway 210 fresh items to confirm the original gate. Report malformed answers separately.

Add a dependency check. On completed uncompressed traces, replay the final answer with the original prompt and the latter half of the reasoning intact. Compare against replacing the first half with an equal-length reasoning prefix from another item, cyclically assigned by item ID. Recompute state and KV from scratch. Require a positive paired 95% lower confidence bound on the loss of correct answers. This tests dependence on prior reasoning, with possible distraction as a remaining confound.

Two published alternatives to screen are [LongProc Travel Planning](https://arxiv.org/pdf/2501.05414), thinking off, 8K, official itinerary validity plus correct backtracking to previously generated partial plans, and LongProc Theory-of-Mind Tracking, thinking off, 2K, official trace match plus per-update correctness. The latter is a short diagnostic given its 33.4% at 8K. Neither has demonstrated adequate 4B performance here. [KOR-Bench](https://arxiv.org/pdf/2410.06526) itself does not guarantee dependence on generated history. If the fresh gate or dependency check fails, retain counters as a diagnostic and report that no published evaluation has qualified yet.

### One method experiment first

Run **paired state–KV exchanges on identical generated histories**, using the existing 720-counter uncompressed traces, X’s original codec, .50, and the actual progressive queue.

At each KV 3→2 decision, fork immediately before the cut. Arm K makes that cut. Arm S instead takes the cheapest available state steps in X order until their cumulative released bytes cover that KV cut. Charge the surplus as unavailable in S. Skip infeasible pairs. Replay identical tokens until the next required cut, recording both arms’ KL against exact state and KV, and the conditional log probability of the correct next counter value, summed over its digits. Include only accesses whose previous value was correct in the common history. Record format tokens separately.

Compare X’s predicted cheaper arm against the observed cheaper arm for each measure. Average differences within text and bootstrap texts, using 95% intervals. Use the existing 100 texts and stop at three GPU-hours, processing complete texts in ID order.

**Kill the score-change proposal if X’s preferred arm does not demonstrably lose on value log probability** while winning on ordinary KL. Zero is the break-even threshold. Forecast unknown. Step 273 argues against expecting a simple global KV multiplier to win.

If the reversal holds, derive prices from the squared gradient of conditional value log probability on independent calibration histories, divided by released bytes. Validate on fresh exchanges before free generation. If both measures reverse, repair the existing marginal-cost approximation first. If neither reverses, retain X and investigate the memory floor. An inconclusive interval warrants more independent histories only if feasible exchanges are plentiful.

### What to defer

Step 305’s automatic move to rival comparisons after a counter gain has lost its rationale. The gain mostly preserved form. Defer 9B, further rounding variants, pruning and another whole-plan predictor. Step 301 already lost on real queues.

[PM-KVQ](https://arxiv.org/pdf/2505.18610) progressively lowers KV. [Joint KV and recurrent-state quantization](https://arxiv.org/pdf/2611.38968) studies state error feedback. [Positions Are Not Facts](https://arxiv.org/pdf/2609.33759) distinguishes record retention from correct use. None establishes the marginal exchange rate for preserving generated information under this joint dynamic budget.

Requirements:

- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Compare irreversible state and KV cuts under one fixed budget.
- 2026-12-28 — “정답률을 직접 사용하는방법이잖아” — Use accuracy for evaluation only. Derive any replacement price from calibration logits.
- 2026-12-29 — “망각이 일반적으로 효과가 있으면 고려해도 되지 그게 이번태스크에만 들어맞는 역할이면 크게 의미가 없고” — Require evidence of retained content beyond task-specific completion.
- 2026-12-29 — “토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까” — Retain head-level allocation.
- 2026-12-30 — “이전 score 관련 실험들과 관련 연구들을 참고해서 근본적인 gap, solution 에 대한 프로세스 밟아봐” — Test the remaining score hypothesis against earlier negative results and published methods.
- 2026-12-30 — “배분 전체 점수가 효과가 있나? 그럼뭐 예측기를 쓰면 되는데 actquant 처럼” — Respect Step 301’s failed whole-plan transfer before fitting another predictor.
- 2026-12-30 — “뭘하고 잇지? 왜 수학에만 집중하지? 망각이 일반적으로 긴 출력에 중요한지 분석하지 않았나?” — Separate generated-history dependence from completion outside maths.
- 2026-12-30 — “여러가지 테스트 해서 뭘로 사용할지 제안해” — Recommend one provisional published evaluation and specify two alternatives with qualification tests.