## 1. What the user wants

A better way to decide **which state and KV precisions to lower, and when**, as generation fills a fixed memory budget. A better state quantizer under those changing precisions is equally valuable. Both must improve long-generation results at measured peak memory and work beyond one hybrid architecture.

The immediate question is whether a score outside the gradient and output-distance family can make better decisions. Accuracy is for judging the answer. Token selection, lower V widths, pruning, another static baseline and deliberately shortening reasoning are outside this recommendation.

## 2. What the evidence covers

| Approach | Evidence and limit |
|---|---|
| Progressive allocation | Step 420, Qwen3.5-4B W4, 50% budget, 4–16K, maths, puzzles and KOR logic. The joint queue beat [PM-KVQ](https://arxiv.org/abs/2505.18610) with [GGA+PW](https://arxiv.org/abs/2610.39931) at mean five bits by 5.53 points [2.52, 8.62] at matched peak, mainly through finishing. At 60% no consistent lead. |
| Gradient, JSD, interaction and learned damage scores | Earlier chunked JSD lost to gradients. Step 294 searched 42 queues on 16 calibration texts and checked another 16 without establishing 3% lower KL. Step 383’s state score lost 3.75 accuracy points [0.9, 6.6] to GGA at 8–16K. Step 423’s own-generation distance repeated the wrong decisions. Better distance prediction has no established accuracy payoff. |
| Timing and head order | Step 397 beat shuffled KV heads by 3.81 points, but step 396 against measured PM-KVQ ordering gave +2.31 [−0.4, 5.0]. Step 406’s best choice between joint and five-bit-first schedules by length gains only (4.50 + 0)/2 = 2.25 points over joint on those recorded 4K/8K means. |
| Individual allocation and agreement | Step 427’s perfect four-order chooser gained at most 0.75 [0.12, 1.50] on jointly finished 8–16K answers. Including unfinished answers gives 10.6 in hindsight but −0.50 on independent draws. KOR’s upper bounds remain 4.8–6.7. Step 425’s agreement advantage mostly tracked completion. Forced deadlines in 426 left correctness differences up to 3.8 points unresolved. |
| State storage | [Directional rounding](https://arxiv.org/abs/2610.15709), dither, write correction, grid reuse and residual projection have partial or adverse results. Stochastic rounding halved Falcon’s replay KL but worsened Nemotron’s four-bit KL 2.24-fold. Eight-text replay cannot bound generated accuracy. Removing seven waiting slots buys only 308 tokens, worth 1.84–2.22 points on unchanged recorded trajectories (424). |

Untried full low-rank bypass, [LeapQuant compensators](https://arxiv.org/abs/2609.38166), feedback buffers and shared-request allocation need separate byte accounting. Keep them behind the same-storage test. Survey alternatives involving unstable directions, associative margins and finite disturbances lack a demonstrated connection to the decisions lost here. Token eviction and benchmark-trained rewards conflict with instructions.

## 3. The problem worth solving

**Why does a much more faithful state sometimes produce fewer correct completions?**

At 8K under falling widths, folding once per nine writes lost seven points to every-write coding across four draws despite much lower KL. On counters it preserved the program longer. Step 430 found that simultaneous removal and writing nearly cancel in slow heads, making their net update disappear on rounding. Delaying the write changes that cancellation. This extends the question raised by [Cannot Forget, Cannot Stop](https://arxiv.org/abs/2612.29580).

But measured retention already orders the two folding rules incorrectly. The rival explanation is that repeatedly recoding waiting vectors changes useful reasoning independently of net-update suppression. The existing evidence establishes neither cause under falling widths.

## 4. One deciding observation

Run a **crossed test of transition timing and waiting-vector recoding**. Reuse step 430’s W1, A and R1 implementations. Add R1 with waiting vectors recoded every step. Verify identical unquantized recurrence first.

Use Qwen W4, step 420’s packed joint queue, 50%, 8K, 200 maths/puzzle items × four paired draws, identical slots, sampling, cuts and measured peak. Preserve eight waiting slots. On 48 separate calibration histories replay actual falling widths and measure, per head and width,

\[
s=\frac{\sum_t\langle\Delta_t,\Delta_t-\widehat\Delta_t\rangle}
{\sum_t\|\Delta_t\|^2}.
\]

Here the exact and stored net updates start from the same decoded state. Rank codecs by absolute suppression pooled over the slowest tenth. Independently rank by natural completion on unlabeled calibration generations. Freeze both before grading.

Compare each intervention against W1 and the two factorial effects. Count natural correct answers, completion, and paired correctness changes among jointly finished texts. Use simultaneous paired item-bootstrap intervals.

**M = 3 accuracy points. U is unknown.** Step 422’s +1.78 [−1.17, 4.72] for uncompressed caches inside the wall cannot bound a changed trajectory. This factorial is the smallest direct test. Retire suppression as the selector if its preferred codec loses significantly or its gain’s upper bound is below three. Apply the same rule to completion. Advance a codec when its lower bound reaches three. Otherwise double independent items once, then park unresolved results.

Cost is 3,200 judged generations, at most 26.2 million generated tokens, plus calibration and replay. Report GPU-hours, peak and throughput separately.

## 5. Alongside

Prepare identical tests on Falcon and Nemotron, KOR and 16K. Check packed parity and optimize state cuts independently. Have Codex and Claude challenge the frozen design before implementation.

Requirements:
- 2026-12-18 “그니까 정답률 자체를 쓰면 벤치마크에 너무 종속적이 잖아” — No accuracy-trained score.
- 2026-12-19 “같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨” — Same storage, measured peak and throughput.
- 2026-12-24 “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Actual falling widths under a fixed cap.
- 2026-12-29 “토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까” — No token-level allocation.
- 2026-12-29 “망각이 일반적으로 효과가 있으면 고려해도 되지 그게 이번태스크에만 들어맞는 역할이면 크게 의미가 없고” — Test the mechanism across tasks without forcing earlier termination.
- 2026-12-30 “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Test a score and a storage intervention together.
- 2026-12-31 “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Prepare cross-architecture replication.
- 2027-01-01 “GGA+PW + KV 고정 배분 는 재지 마셈” — No new fixed-split run.
- 2027-01-02 “ㄴㄴ v 내리는 거 하지마셈 급한거도 아닌데 그니까 성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지.” — Preserve the existing precision menu.
- 2027-01-02 “KL 말고 다른 방향으로 가능한지 다른 모델들과 논의해서 프로세스 밟아봐” — Compare two non-KL selectors and require joint review before building.