## Recommendation

**Start with Nemotron-3-Nano-4B and Falcon-H1-Tiny-R-0.6B.** Test the same allocation procedure on both before developing another Qwen-specific score. Fetch Jamba-Reasoning-3B alongside them for the next test.

| Model | What it distinguishes |
|---|---|
| Nemotron-3-Nano-4B | Mamba-2 without key-wise erase, with 3.28 times Qwen’s state-to-KV element ratio |
| Falcon-H1-Tiny-R | Mamba-2 with parallel attention and exactly Qwen’s ratio of 768 tokens |
| Jamba-Reasoning-3B | Mamba-1, where neither a matrix head nor a shared scalar decay can be assumed |

Falcon is essential. A failure on Nemotron alone could reflect its memory proportions. Granite is a useful replication after these two. Another GatedDeltaNet model adds little now.

## What remains unexplained

The user wants an effective, efficient score and search, and a state quantizer designed for precision that falls during generation. The strongest evidence concerns **how often state is rounded**. The evidence for choosing which head to lower next is considerably weaker.

Step 299 reduced state KL to .477, .418 and .329 of rounding every write on held final plans. Yet step 305 lost 3.5 points on maths and puzzles at 8K .50. Its 3.8-point counter gain mostly preserved output format. Step 317’s .646 on held 8K plans became .979 on gradual queues. Step 318 found almost additive damage, but only for one allocation. Additivity does not establish that the marginal prices rank competing moves correctly.

Three explanations compete.

- Repeated rounding accumulates whenever the recurrence preserves old errors. Periodic encoding should help both Mamba-2 models.
- GatedDeltaNet’s erase operation repairs some previous errors. Without it, low-width Mamba states may become unusable even with periodic encoding. E-0186’s severe Nemotron rounding failures make this credible.
- Prices work locally but misvalue state against KV over time. Periodic encoding succeeds, yet exchanging equal bytes between the two improves the chosen plan.

I favour the first explanation for storage damage. The third remains open for search.

## One first experiment

Run a paired, teacher-forced replay using E-0186’s reference harness, with Qwen as the positive control. Smoke-test one text and estimate cost before committing the three-GPU-hour pilot.

Use step 299’s eight held texts, 8K target, .50 cap, fixed weights within model and separate calibration texts. Recompute each model’s byte ledger including scales, convolution state, pending writes and KV residual window. Record whether the starting format fits and where both components actually undergo cuts.

For Mamba-2, buffer eight records of \(a_t,\Delta t_tx_t,B_t\), using the existing PW storage precision and charging shared entries once. Reconstruct each read by applying \(S\leftarrow a_tS+(\Delta t_tx_t)B_t^\top\) in order. Include the ninth update, encode once and clear the buffer. Preserve pending writes across width changes. Disable fitted erase/write correction and dither in every arm.

Recompute calibration prices as half the mean squared first-order change in subsequent token log probabilities. Keep state widths 8/6/4/3/2 and K,V widths 4/3/2. At overflow take the smallest incremental price per actual byte released.

Replay four arms:

1. The resulting gradual schedule with periodic encoding.
2. Identical cuts and reserved bytes, rounding every write.
3. Periodic encoding with KV prices multiplied by four.
4. The same with KV prices divided by four.

The factors repeat step 308. Measure cumulative exact-reference KL from first cut through common reach, separately reporting state-only replay with identical cuts and exact KV. Keep batch shape identical and repeat arm 1 because step 318’s individual-text repeat check failed.

**Kill the unchanged codec** if state KL exceeds .85 of arm 2 on both Mamba models, using step 299’s original minimum improvement. **Reject the unchanged exchange rate** if either alternative reduces total KL by at least 10% with a paired interval excluding parity, the earlier total-damage threshold. Treat insufficient cuts or wide intervals as inconclusive. Numerical forecast outside Qwen is unknown.

If both pass, repeat at 4K and .60, then judge fresh long outputs. If only the codec fails, test channel-separated scaling. If only prices fail, measure the offending state/KV exchanges directly. Failure on both Mamba models alongside Qwen success supports GatedDeltaNet dependence. Jamba then tests whether the broader procedure survives with channels as units and elementwise decay.

## What to defer

Continue step 322’s uncompressed task screening. Do not transfer the square-root period law, build packed kernels, or pursue KV timing yet. The earlier inference from held final plans was wrong. Owed 19 loses its automatic trigger. Owed 1, 2, 5, 8, 12, 13 and 16 remain necessary before corresponding accuracy, search or equal-peak claims, independently of this pilot.

[ReplaySSM](https://arxiv.org/abs/2610.13778) already implements buffered recurrence across both families. [PACE](https://arxiv.org/abs/2610.29545) already supplies periodic rounding and mixed state widths. [Q-Mamba](https://aclanthology.org/2025.findings-acl.551/) supplies separate state and channel scales. [PM-KVQ](https://arxiv.org/abs/2505.18610) supplies progressive KV compression. The remaining opportunity is to demonstrate that pricing competing irreversible state and KV changes together improves decisions under a growing cache.

Requirements:

- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Replay actual gradual reductions under a fixed cap.
- 2026-12-27 — “아 그래서 8비트 pw를 상한으로 두고 하라 했잖아 16비트는 안좋다는 걸 너도 잘알잖아” — Start every candidate at eight-bit state with PW.
- 2026-12-29 — “토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까” — Keep head-level decisions and exclude token allocation.
- 2026-12-29 — “기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지” — Require measurable improvement against competing decisions.
- 2026-12-30 — “왜 4k로만 판단하고 잇는 거고 왜 손실이 저장할때만 생기는 거지? 그걸 비트로 보상이 안되나? 저장 손실에 대한 근본적인 해결책이 뭔데?” — Start at 8K and separate storage frequency from bit allocation.
- 2026-12-30 — “뭘하고 잇지? 왜 수학에만 집중하지? 망각이 일반적으로 긴 출력에 중요한지 분석하지 않았나?” — Preserve multiple long-output evaluations and distinguish content from completion.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Test the allocator and state codec separately within one experiment.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Prioritize two contrasting Mamba-2 hybrids and a structurally different Mamba-1 hybrid.