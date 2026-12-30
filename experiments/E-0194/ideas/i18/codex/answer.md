## Recommendation

Keep the (bits, slots) format. Stop developing it on the strength of held-plan fidelity. **Test whether choosing when to surrender write-buffer space preserves useful generation under a fixed memory cap.** This gives targets 1 and 2 a common experimental question.

### What went wrong

The user wants a better allocation procedure and a better state quantizer, demonstrated through long-output performance at equal measured memory. The existing advantage over published baselines largely reflects the ability to continue generating. It does not establish that the allocation score makes good decisions.

Three explanations compete for step 317's disappointing result.

1. **Exposure.** Holding the final plan applies its benefits throughout the text. Gradual allocation spends little time there. This predicts a larger advantage nearer the limit.
2. **Accumulated state damage.** Earlier decisions determine what remains available when the final plan arrives. Even identical final formats can produce different continuations.
3. **Poor head prices.** The search chooses the wrong exchanges. This predicts that simpler choices outperform it on actual queues.

Exposure has the strongest direct support. At 4K the real Q/G divergence ratio improves from roughly .94 to .78 in the last 128 tokens. At 8K, 22 of 40 texts end before 9,000 tokens. Even the seven reaching the limit reportedly give .897, far from the held-plan .61. Exposure explains part of the discrepancy. The remaining difference needs investigation.

The search has some value. Q beats the plain swap on real queues by 7.9% and 3.7%. The extra benefit of head-specific prices over common ratios is much less convincing.

The most important omitted result is r3759. After X exhausted memory, allowing it to continue **without any further compression** recovered only .18 [.14, .22] of the uncompressed model's additional correct lines. An earlier intervention recovered .77 [.67, .87]. A continuation can already be damaged before the last cut. Whether this happens under periodic rounding remains unknown.

### One test first

Use Qwen3.5-4B W4, the 720-line counters, 100 fresh paired texts, the existing .50 cap and step 305b generation settings. Keep the same KV codec, widths, prompts and sampling seeds.

Run four arms.

- **G** uses the existing fixed eight-slot queue and joint width search.
- **Q** uses the existing gradual search over widths and eight, three or one slots.
- **L** follows G exactly until its next KV block cannot fit. Thereafter permit slot reductions only, selected by Q's existing incremental damage per byte, until the next block fits. Repeat until exhausted.
- **H** continues G beyond its limit with its final format unchanged, deliberately exceeding the cap for diagnosis.

Include the uncompressed reference. Reuse G's generated prefix for L and H. Verify identical prefix tokens. At every shrink, incorporate pending writes before releasing storage. Use each prompt's actual ledger limit and the common additional reach of Q and L, expected to be approximately 384 tokens. Report any difference in reach.

Measure correct lines over all 720, correct lines up to G's limit, additional correct lines, new errors per 100 lines and format failures. For the continuation, divide aggregate additional correct lines by the uncompressed reference's count over the same token interval. Bootstrap paired texts.

**Decision rule.** Retain the earlier .50 continuation-quality threshold from step 290 and the two-point whole-task improvement threshold from step 308.

- If Q clears both against G and beats L with a positive 95% lower bound on whole-task accuracy, pursue the joint search. Its timing earns credit.
- If L clears both and Q shows no advantage, adopt delayed slot release as the simpler challenger. The format earns credit independently of sophisticated search.
- If H falls below .50 and Q succeeds, investigate preservation of earlier state content as the mechanism behind the search.
- If H succeeds while Q and L fail, investigate the damage of shortening the buffer itself.
- If both feasible arms' upper bounds fall below either required threshold, retire this format as a practical improvement here. An interval crossing a threshold remains unresolved.

Forecast unknown. The .18 and .77 precedents justify this experiment, while G's substantially better format retention prevents transferring either number directly.

### What waits

The earlier mistake was treating held-plan improvement as a forecast of gradual performance. Keep the failed fidelity gate closed. This is a separate test of useful additional capacity.

Do not pursue head 720 exceptions, further KV price multipliers, pruning, added forgetting or 9B now. Step 308 remained statistically open, so owed item 4 has no demonstrated trigger. Items 9 and 10 are substantially complete apart from generated outcomes. Finish item 15 before claiming calibration savings.

Use fresh texts as owed in item 5. The diagnostic can use ledger accounting. Before claiming equal-memory superiority, complete items 1, 2, 8, 12 and 13, including physical reuse, transient storage, throughput and matched published competitors.

[PACE](https://arxiv.org/abs/2610.29545) establishes periodic rounding. [GGA+PW](https://arxiv.org/abs/2610.39931) already compares spending memory on recent writes versus matrix precision. [PM-KVQ](https://arxiv.org/abs/2505.18610) progressively lowers KV precision. The remaining question is whether surrendering recurrent write storage at the right time preserves useful output as KV grows. That is the claim worth testing.

Requirements:
- 2026-12-19 — "같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨" — Require physical storage reuse and throughput measurements.
- 2026-12-24 — "정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥" — Compare irreversible joint decisions under a fixed cap.
- 2026-12-28 — "PW는 모든 state quant 에 넣는게 아니냐고" — Every feasible state format retains a write buffer.
- 2026-12-28 — "정답률을 직접 사용하는방법이잖아" — Correct lines judge locked decisions and never supply their prices.
- 2026-12-29 — "기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지" — Require a measurable improvement over the simpler alternative.
- 2026-12-29 — "토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까" — Retain head-level decisions.
- 2026-12-30 — "뭘하고 잇지? 왜 수학에만 집중하지? 망각이 일반적으로 긴 출력에 중요한지 분석하지 않았나?" — Test generated content beyond mathematical reasoning.
- 2026-12-30 — "일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행" — Separate the value of the state format from the value of searching its timing.