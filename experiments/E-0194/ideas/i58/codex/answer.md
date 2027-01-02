## Recommendation

Pursue contribution 1. Test whether **the path by which KV reaches two bits changes what the model remembers**, even at identical final widths and identical times of each cut. If it does, the search must price irreversible conversions alongside the cost of holding fewer bits.

### What the evidence establishes

The user wants a principled way to choose which KV and recurrent-state heads lose precision as generation fills a fixed memory budget. A better result obtained simply because competing methods waste memory does not establish that contribution.

Step 420 establishes a genuine deployment advantage of 5.53 points [1.72, 9.52] over PM-KVQ with a five-bit GGA+PW state at matched measured peak. More answers finish. Step 391 also found a narrower result missing from the supplied summary. Our KV order beat PM-KVQ’s order by 3.50 points [0.7, 6.4] pooled across 8K and 16K, holding state cuts fixed. On counters the difference was −0.28 [−1.64, 1.13].

The fundamental obstacle is that we have repeatedly optimized a quantity without establishing that it governs correct answers. Own-trajectory divergence still reversed the write-rule comparison in step 423. The genuinely different agreement score mostly measured completion in step 425. At a common deadline, step 426 found zero pooled accuracy difference. Step 427 closes selection among four existing orders for finished-answer content only.

### Competing causes

Step 438 favors sustained exposure over a short disturbance. Only 3.5% of excess slips occurred within 256 tokens of a batch cut. Three explanations remain.

- **Low precision itself.** Two-bit reads cause mistakes regardless of conversion history.
- **Repeated conversion.** Rounding through three bits destroys distinctions that a direct four-to-two conversion preserves. The resulting errors persist on every subsequent read.
- **Late difficulty.** The same precision change hurts more late in a computation, independently of conversion history.

Exposure has the strongest evidence. Repeated conversion is the most actionable unresolved explanation. The synthetic error ratio of 1.22–1.32 in survey s5 motivates testing it, but establishes nothing about our actual converter or answers.

### One first test

Use the 100 Qwen counter prompts, seeds, 60 slots, .50 budget and 10,881-token comparison limit of r5193. Replay the method’s exact schedule and every-write state codec.

- **A** uses the current progressive KV conversion.
- **B** keeps a diagnostic shadow of each four-bit representation immediately before its conversion to three bits. At the scheduled two-bit conversion, encode those original four-bit values directly using the production converter. Entries first stored at three bits follow A. All other operations remain identical.

The shadow exceeds the cap and is solely a causal intervention. Verify identical tokens before the first affected conversion and record whether codes actually differ. Reuse A if replay parity holds.

Measure paired correct lines per hundred, separately reporting lines both wrote and fresh recall slips using step 438’s reader. Bootstrap whole prompts at 95%. Repeated conversion predicts fewer fresh slips and more correct shared lines in B. Both competing explanations predict zero systematic difference.

**M = 1.9 lines**, the existing counter decision threshold. **U is unknown.** In `results.jsonl`, r5193 gives 47.0 − 45.0 = 2.0 points [0.57, 3.41] for keeping KV at four bits. That intervention changes exposure too and cannot bound direct conversion. The proposed two-arm intervention measures the recoverable effect of this specific replacement.

If the upper confidence bound is below 1.9, retire this replacement. If the lower bound reaches 1.9 and shared-line accuracy improves, proceed. Otherwise add one independent draw, then park if unresolved. A gain confined to producing more lines fails the content hypothesis.

### Method if supported

On independent calibration sequences with known recall targets, measure each legal cut’s increase in fresh retrieval mistakes per subsequent query, conditional on its previous widths. Include direct four-to-two transitions. Sum those empirical rates over remaining queries and minimize cumulative mistakes subject to the measured byte constraint at every allocation event. Search over irreversible head-width paths, retaining conversion history and removing dominated paths. State cuts can finance retaining four-bit KV until a direct conversion fits. Compare against the same search without history and against nested coding. No completion score, gradient, benchmark fitting or adjustable penalty enters this objective.

### Prior work and decisions

[PM-KVQ](https://arxiv.org/html/2505.18610v2) already shrinks KV under memory pressure. [Downshift §3.2](https://arxiv.org/html/2612.18060v2) already avoids requantization through nested representations. [Joint KV and recurrent-state quantization](https://arxiv.org/html/2611.38968v1) evaluates a width grid. The potential contribution is choosing conversion paths jointly with recurrent-state cuts. Nested coding itself is published.

The strongest measured PM-KVQ combination is already included. Downshift’s nested format deserves comparison if the cause survives. Owed 93 must precede any new score’s answer evaluation. None of the outstanding items precedes this two-arm diagnostic. Owed 97 remains relevant only to interpreting divergence.

The mistaken decision was treating step 399’s timing advantage as a complete explanation. Continue step 438’s causal inquiry. Defer another state correction, allocation sweep, forced-answer test and lower V widths. Steps 432 and 435 give little reason to prioritize another state repair.

Requirements:
- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Joint irreversible allocation under a fixed cap.
- 2026-12-28 — “단계적으로 낮추는게 의미가 있는게 아니라 어떤 기준을 가지고 state 와 kv를 낮출지를 결정할 수 있는게 우리 기여점이라니까?” — A measurable criterion for choosing cuts.
- 2026-12-30 — “1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법” — Prioritize the first contribution on current evidence.
- 2026-12-31 — “하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Require replication on another hybrid before claiming generality.
- 2027-01-02 — “ㄴㄴ v 내리는 거 하지마셈 급한거도 아닌데” — Keep the existing precision menu.
- 2027-01-02 — “KL 말고 다른 방향으로 가능한지 다른 모델들과 논의해서 프로세스 밟아봐” — Propose retrieval mistakes as the alternative objective.
- 2027-01-02 — “그니까 우리 목표 기여 부분에 대해서 계속 관련 연구 찾아서 근본적인 gap, hypothesis, solution, method 찾는게 유일한 진행상황임 계속 프로세스 밟아” — Link published work to a falsifiable mechanism, intervention and conditional method.