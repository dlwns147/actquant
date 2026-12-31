## Recommendation

**Test whether the score earns anything once a simpler allocator can reach exactly as far.** Keep the plain state codec for this test. Give the rounding predictor one more, substantially harder comparison before investing in it.

### What stands in the way

The user wants a principled, efficient criterion for choosing which state and KV precisions to lower as generation consumes a fixed memory budget. A gain from letting state shrink at all does little to establish that criterion.

Three explanations compete.

- **Reach dominates.** At .50, Op beats five-bit H by 13.2 and 7.5 points at 4K and 8K. Within H’s reach the differences are −0.2 and +0.8. A simpler allocator reaching the same floor should recover nearly everything.
- **Allocation quality matters mainly after substantial compression.** At 16K, X leads H by 6.8 points inside H’s reach. On Falcon-H1R, changing the head order and changing the width mix independently reduced KL (r4347). This predicts an advantage over simpler allocations even at identical reach.
- **The score improves fidelity without improving answers.** On counters the head-order advantage is +0.41 [−0.50, 1.32]. Falcon-Tiny’s KL ratio against GGA is 1.10 (r4276). This predicts inconsistent answer gains across architectures despite some substantial KL reductions.

Reach currently has the strongest support. The .60 comparisons strengthen that reading but cannot establish a ceiling. More memory changes the generated trajectory, and even an uncompressed model can lose answers that compression wins. Step 336’s original ceiling was already contradicted by r4071.

### One test first

Finish the pending 16K .50 Op reading and its reach decomposition (owed 66). Use that cell for **one paired, equal-reach comparison**, since it has the strongest remaining evidence of an advantage inside H’s limit.

Use Qwen3.5-4B W4, the existing 200 items and two seeds, identical prompt handling, window, sampling, packed codec, nearest rounding and PW at every write.

1. **Op** uses the current damage-per-byte queue.
2. **GGA order** replays Op’s exact KV cuts and state width counts at each event. For every required state transition, lower the eligible head with least incremental GGA Eq. 8 cost, breaking ties by layer then head.
3. **Simple joint control** lowers KV first, then state, following the published joint paper’s priority. Within each memory lower the widest eligible units first, ties by layer, head, then K before V. Start at KV4/state8, use the existing width ladders, and stop cutting immediately when the next allocation fits.

All reach KV2/state2. Verify identical maximum feasible lengths and measured packed peak, including temporary buffers. Fork from the last shared prefix before differing cuts, couple sampling by item, seed and position, and require an identical duplicate to reproduce tokens (owed 2 and 33). The original H1R comparison diverged before any differing cut in all 109 puzzles.

**M = 3 accuracy points**, the existing step 305 decision threshold. **U is unknown** against these controls. Neither has a matched answer row. This comparison is the smallest direct measurement. Score unfinished outputs wrong, bootstrap paired items retaining both seeds, and use simultaneous 95% intervals across the two contrasts. Report calibration cost and throughput.

- Op gains at least three points with lower bounds above zero against both → replicate on H1R.
- Only the simple control loses → retain the joint schedule, use GGA ordering, then isolate the state/KV exchange rate.
- An upper bound below three retires that claimed advantage in this cell. If unresolved, add one independent item set, then park it if still unresolved.

Do not infer that all head selection is exhausted without owed 25. Counter-specific work (5, 61) can wait. The fill comparisons (1) have lost their immediate purpose.

### Rounding and prior work

The January 1 decision to advance the predictor on its absolute pass criterion was too permissive. It scored 9/11 against always-nearest’s 11/11. Its two failures predicted essentially zero where measured ratios were 25.9 and 12.9.

Keep owed 63 and 65. Compare nearest, stochastic and read-shaped rounding against direct calibration KL selection, the published decay gate and the best fixed rule. Require more correct decisions than the strongest control on fresh mixed-winner cells before coupled generation. Otherwise retire the predictor. Do not restore the complete X codec on its pooled +0.44 [−2.31, 3.12].

[Joint KV/state quantization §4.5](https://arxiv.org/html/2611.38968) searches uniform pairs. [GGA+PW](https://arxiv.org/html/2610.39931) optimizes state widths globally. [PM-KVQ](https://arxiv.org/pdf/2505.18610) progressively lowers KV. None establishes the value of this joint ordering. [LoReS Table 6](https://arxiv.org/html/2611.01864) already examines rounding reversals.

The strongest practical five-bit PM-KVQ combination is included. At .50 label the integer program infeasible and disclose its two-bit fallback. Complete original-code checks before claiming published-method parity. Do not rerun the prohibited fixed-split baseline.

Requirements:

- 2026-12-24 “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Equal measured peak and dynamic reductions throughout generation.
- 2026-12-28 “단계적으로 낮추는게 의미가 있는게 아니라 어떤 기준을 가지고 state 와 kv를 낮출지를 결정할 수 있는게 우리 기여점이라니까?” — Isolate the criterion at equal reach.
- 2026-12-29 “토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까” — Retain head-level decisions.
- 2026-12-30 “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Assess allocation and rounding separately.
- 2026-12-31 “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Require cross-architecture evidence.
- 2027-01-01 “GGA+PW + KV 고정 배분 는 재지 마셈” — Exclude that arm.