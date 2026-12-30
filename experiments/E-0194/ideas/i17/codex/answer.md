## Recommendation

**Spend five write-buffer slots to keep a state head at three bits when the search would otherwise lower it to two.** Test this inside the existing dynamic allocation before developing another score.

The user wants two distinct contributions that work together. One decides which state or KV precision to sacrifice as generation proceeds. The other makes the resulting low-memory state more accurate. Beating published methods because they leave memory unused does not establish either contribution.

## What the evidence says

Gradual allocation matters. On counters, X beats its own final widths held from the start by 56.2 points at .50 and 22.5 at .60 (step 295). But the ordering remains difficult to improve. Multiplying the two-bit price of slow heads by five saved only 1.1% of KL on actual trajectories (298b). Whole-plan predictors made held-out KL worse at both lengths (301).

The strongest remaining evidence concerns **what a head stores after its last cut**.

- Rounding every ninth write instead of every write reduces state KL to .477 of its previous value at the 4K final plan. At uniform three bits the ratio is .263, at two bits .671 (299).
- Step 300a contradicts the supplied summary. At two bits the gradient predicted 237 millinats per token and measured 159. It **overprices** damage by 1.49 times. Even so, measured three-bit damage is only 12.92.
- Fill improves 720-line counters by 3.8 points, largely through preserving format. It loses 3.5 points on maths and puzzles at 8K .50. KOR logic remains inconclusive. Lower KL alone cannot establish better answers.

Three explanations compete. If repeated rounding dominates, shortening the buffer should hurt even at three bits. If the two-bit representation itself destroys retained information, three bits with fewer slots should win. If autoregressive feedback dominates benchmark differences, improved state fidelity may leave accuracy unchanged. I favor the second explanation for residual state error and the third for the uncertain accuracy payoff.

## The method

For a head with decoded state \(S\), use the existing gated delta update

\[
S'=aS+\beta(v-aSk)k^\top .
\]

Keep the existing fill implementation, including its treatment of decay and pending writes. With \(q\) slots, fold the accumulated updates into the matrix and refit its quantization scales every \(q+1\) writes.

At a proposed \(3\to2\) cut, offer two destinations.

| Matrix bits | FP8 slots | Bytes | Rounding period |
|---|---:|---:|---:|
| 2 | 8 | 7,488 | 9 |
| 3 | 3 | 7,448 | 4 |

The second follows directly from \(8,768-5(264)\). Three is the largest slot count that fits. Pad the spare 40 bytes for the comparison. At transition, fold all pending writes once, encode at the destination width, and reset occupancy. Use separate packed kernels for the two periods.

For each head and destination, replay identical calibration prefixes through the actual transition. Price the incremental mean squared change in future log probabilities divided by two, using the existing 2,048-token horizon and fill gradients. Verify against exact-state KL. Select the cheaper destination at equal bytes, then compete its incremental cost per freed byte against every eligible KV and state cut in the existing queue. No answer labels or fitted exchange multiplier.

## First test

Replay G’s actual .50 trajectories at 4K and 8K on eight paired calibration texts, following step 299’s sample size. Freeze every cut time and KV choice. Compare ordinary G against replacing every two-bit destination by three bits with three slots. Include two bits with three slots, padded, to isolate the cost of shortening the period. Match the transition fold across arms.

Measure total KL against exact state from the first affected cut onward, state-only KL, retained-state norm, packed peak and tokens/s. Limit the pilot to three GPU-hours.

**Kill the universal replacement if total KL falls less than 10% at either length**, using step 299’s existing threshold. The direction is plausible from the twelvefold uniform-width gap. Its magnitude on actual trajectories is unknown.

If it passes, recalibrate the joint queue and test fresh counters, maths, puzzles and KOR logic against G and X. If only some heads benefit, test held-out prediction of the preferred destination before implementing selection. If neither benefits, retain fill and investigate the two-bit scale collapse directly.

## What should wait

Step 207 rejected variable buffers under every-write rounding. Extending that rejection to fill would be wrong because buffer size now determines rounding frequency. Conversely, step 308 cannot establish that the exchange rate is correct merely because three global multipliers fail.

Free the duplicate queue before claiming equal measured peak. The fill-matched rivals, forced-answer KOR checks and length breakdown remain owed before their respective claims. Fresh counter texts are required for score validation. Single-decision exchanges remain conditional on 308. None blocks the codec pilot.

[LeapQuant](https://arxiv.org/abs/2609.38166) and [PACE](https://arxiv.org/abs/2610.29545) already establish periodic rounding. [GGA+PW](https://arxiv.org/abs/2610.39931) establishes gradient allocation and buffered writes. The proposed contribution is choosing between matrix precision and rounding frequency **at an irreversible memory release**, jointly priced against growing KV. Whether that choice pays remains open.

Requirements:

- 2026-12-30 20:29 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Separate the codec contribution from the search contribution and test their combination.
- 2026-12-24 02:20 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve the fixed memory allowance and progressive joint allocation.
- 2026-12-19 23:3x — “같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨” — Reuse packed formats and measure throughput and peak memory.
- 2026-12-28 09:48 — “dynamic state mixed precision 만의 보정식이 기여점이 될건데 휴리스틱 베재하고 논의해서 프로세스 밟아봐 기존 연구도 참고하고” — Derive the alternative from actual storage costs and compare against published buffering methods.
- 2026-12-30 16:51 — “뭘하고 잇지? 왜 수학에만 집중하지? 망각이 일반적으로 긴 출력에 중요한지 분석하지 않았나?” — Require evaluation beyond maths and distinguish content preservation from completion.