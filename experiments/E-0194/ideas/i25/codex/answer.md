## Recommendation

**Measure the loss from the starting state and KV codes separately, in one engine, before changing the score or building a smaller state quantizer.**

The user wants an efficient score and search that improve dynamic joint allocation, and a hardware-friendly state quantizer that works across hybrid architectures. Better use of memory than a published baseline is insufficient evidence that our score is better. Accuracy judges the method. It cannot supply its prices.

## What is actually blocking progress

The current score predicts much of what it was designed to predict. On Falcon-H1R, single-cut state and KV ranks exceed .99. Even so, the most expensive 2-bit state heads inflate summed predicted damage 21-fold (r4356). Accurate rankings do not guarantee accurate marginal costs after earlier cuts.

More importantly, the opportunity to improve those decisions appears small on Qwen counters.

- Removing every cut returns 0.48 points [−0.74, 1.66] on common lines (r4392). Changing the state-head order alone returned −0.41 points for our score against GGA (r4334).
- A sixteenfold change in relative KV prices produced no demonstrated gain (r3973).
- The starting codes apparently cost 2.74 points [0.10, 5.53], but the reference used another engine. An earlier sample gave only 1.0 point over all lines (r3926).
- Releasing write slots at the end already bought 385 tokens and just 0.45 points [0.36, 0.54] on counters (r4072), although it gained 3.8 points on short maths and puzzles (r4075).

The best-supported explanation is that **substantial damage happens before allocation has much freedom**, followed by a separate limit on how far generation can continue. The first-quarter deficit supports this. Its source remains unidentified.

The 1.66 upper endpoint falls below the existing 1.9-point content threshold for removing all cuts. It is not a mathematical ceiling on every alternative plan. Some cuts could help, and their interaction interval includes substantial effects. Nor does this settle other architectures. Nemotron's state cuts account for .62 of queue KL at 8K (r4197).

## One test first

Run a paired 2×2 starting-code experiment on the 100 step-336 Qwen3.5-4B counter prompts, fixed W4, using G's engine throughout.

| Arm | Recurrent state | KV |
|---|---|---|
| A | Uncompressed | Uncompressed |
| B | 8-bit fill | Uncompressed |
| C | Uncompressed | 4-bit |
| D | 8-bit fill | 4-bit |

Use the existing eight FP8 pending writes, nine-write fold, KIVI groups of 128, rotation and exact recent window wherever applicable. Disable subsequent cuts. Uncompressed arms are diagnostic controls only. Keep batch layout, prompts, sampling parameters and per-item random draws identical. Duplicate D to check reproducibility. Use the frozen step-336 line windows, counting missing lines wrong. Report all 720 lines separately, fresh recall errors, format failures and next-token KL on identical prefixes. Five arms cost approximately 1.75 GPU-hours from `facts.md`.

Measure state recovery C−D, KV recovery B−D, total A−D and interaction A−B−C+D. Bootstrap paired prompts with simultaneous 95% intervals.

**M = 1.9 common-line points**, retaining step 336's decision threshold. **U is unknown** for either starting codec. The cross-engine difference cannot bound either component or their interaction. This experiment measures the opportunity from removing each source of distortion.

- State recovery lower bound ≥1.9 → investigate accumulated eight-bit write error under fill, then test a same-byte replacement through actual falling widths.
- KV recovery lower bound ≥1.9 → improve the four-bit representation at unchanged bytes. If both qualify, start with the larger lower bound.
- Only joint recovery qualifies → investigate how state error changes subsequently stored KV on identical prefixes.
- All upper bounds below 1.9 → retire starting-code recovery here and measure attainable reach from reducing actual minimum-format overhead.
- Otherwise double the independent prompts once, then park unresolved branches. Duplicate divergence invalidates the attribution.

## What waits

The December 31 13:18 fallback to smaller minimum-state storage was premature. Even eliminating the entire existing state buys only about 1,248 tokens (`facts.md`). The permitted savings are smaller. Do not start another gradient variant, whole-plan predictor, pruning method or token-position search.

Owed 33's coupling control applies immediately. Owed 1, 2, 8, 12 and 13 precede competitive memory claims, and 5 precedes crediting a new price. Owed 25 remains necessary for a general claim about marginal rankings. Owed 19 loses its trigger here. Finish the running measured-price comparisons without delaying this test.

[Joint KV and state quantization](https://arxiv.org/abs/2611.38968) already separates the two memories and reports task-dependent sensitivity. [GGA+PW](https://arxiv.org/abs/2610.39931), [PACE](https://arxiv.org/abs/2610.29545) and [PM-KVQ](https://arxiv.org/abs/2505.18610) cover the principal component methods. The unresolved question is which starting distortion survives periodic writes and subsequent joint lowering. PM-KVQ on GGA+PW mean five bits was the strongest counter rival in r3584, against X. Its matched-fill comparison with G remains outstanding. It cannot identify the starting loss.

**May the published rivals also use G's nine-write fill rule in the final matched comparison?**

Requirements:

- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve dynamic joint allocation under one fixed cap.
- 2026-12-19 — “같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨” — Require same-byte codec improvements and measured throughput.
- 2026-12-28 — “그니까 정답률에 대한 근본적인 분석을 반영해서 해결책을 제안해야지 accuracy 만 보는게 아니라 토큰 로짓 등 모든 걸 고려해서” — Measure logits, recall failures and generated answers separately.
- 2026-12-29 — “기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지” — Require measurable improvement over the current method.
- 2026-12-29 — “토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까” — Retain head-level decisions.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Keep score, search and state representation as separate testable objectives.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Require replication on a Mamba-2 hybrid before generalizing.