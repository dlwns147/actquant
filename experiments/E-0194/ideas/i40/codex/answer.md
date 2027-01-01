## 1. What the user wants

With weights fixed, decide **which state head or KV head to compress next as generation consumes a fixed memory budget**, and how to quantize the changing state. The criterion should follow from a model of the error, work across hybrid architectures, and improve generated answers. Accuracy judges the method. It cannot train the score.

Keep individual state heads and individual K or V heads as the units. Leave token selection, pruning and hand-picked forgetting rules aside. Use .50 and .60, MATH, ZebraLogic and KOR-Bench logic, with counters as a separate content check.

## 2. What the evidence establishes

| Approach | What was actually tested and what remains open |
|---|---|
| Static allocation and progressive KV | [Joint quantization](https://arxiv.org/abs/2611.38968) with its asymmetric codec and PW nearly collapsed on Qwen at .50/.60 (367), without its full feedback buffer. [PM-KVQ](https://arxiv.org/abs/2505.18610) with sensitivity and integer programming is competitive at .60. At .50 its program is infeasible and falls back to two bits. |
| Joint dynamic allocation | Against the strongest fixed-state width with the same gradual KV driver, the joint queue gained 10 points at .50 over 4K/8K, only 0.56 inside that rival’s reach (401). Three different schedules averaged 60.7/60.5/60.8 over four draws (406). Dynamic allocation earns its place. Its particular ordering remains unproved. |
| Gradient, finite perturbation, JSD/KL and learned plan scores | Earlier JSD and gradient comparisons, signed errors, interactions and whole-plan predictors have been explored. The 42-queue search and independent check found no 3% KL improvement (294). Falcon’s single-head state and KV ranks exceed .99 on eight calibration texts (333/337). Neither establishes answer quality. |
| Ranking under generation | At .50 over 8K/16K, [GGA+PW](https://arxiv.org/abs/2610.39931) head costs beat the project’s state score by 3.75 points despite 1.70 times its fixed-text KL (383/387). KV ranking beat permutation by 3.81, but its advantage over published sensitivity remains uncertain (396/397). Falcon’s 109-puzzle fork allows −5 to +6 points (375). |
| State representation | Rotation helped Nemotron and hurt Qwen. Stochastic rounding helped Falcon, with mixed transfer (322/363/403). Dither and write correction together gained 0.44 [−2.31, 3.12] on four Qwen cells (376). Residual repair failed on eight 7,500-token texts with exact KV (410). These tests leave dynamic joint answers open. |

The W4-only reference changes little. Against the starting codes it gained 0.42 [−2.67, 3.50] points across three lengths, using another engine (408). Removing all cuts at .60 returned −1.17 [−4.08, 1.75] (407). **Neither reference bounds what another allocation can achieve.** Compression itself changes generation.

## 3. The problem worth solving

Determine whether **the best state write rule changes when precision starts falling**.

Coding once every nine writes reduced fixed-text error across four hybrids. Yet on Qwen 8K .50 it lost 7.25 points against coding every write, while gaining 3.71 counter points at .60 (399d). At 4K .50 every completed answer was correct. At 8K .50 only 64.2−62.0 = 2.2 points could be recovered by repairing completed answers alone. At KOR .50 that ceiling is 86.1−52.6 = 33.5 points. The tasks expose different failures.

My hypothesis is that rounding changes the effective retention of earlier information, with different consequences before and after compression. The rival is that the initial eight-bit trajectory already determines the difference. [Rounding stalls](https://arxiv.org/abs/2612.29580) and [controlled forgetting](https://arxiv.org/abs/2611.40077) support investigating retention, but neither establishes this interaction.

## 4. One deciding observation

Run a **two-by-two crossover at the first state-width reduction**. This combination is missing from the records.

Use Qwen3.5-4B W4, step 399d’s Og tables, exact prompt, identical packed bytes, eight PW slots, nearest rounding, identical KV operations and matched sampling. Independently choose every-write or once-in-nine coding before and after that reduction. Preserve the actual matrix and pending writes across the switch. Verify constant-rule arms against Og and Of.

Start with 200 fresh 8K MATH/ZebraLogic items × two draws at .50, 208 KOR items × two draws and 100 counter texts. Record correct-and-finished, completion time, recurrence decay lost to rounding, token logits, and correct lines among jointly written lines. Bootstrap paired items with simultaneous 95% intervals.

- **M** = 3 accuracy points over the better constant rule, with no 3-point task loss. Counter content requires 1.9 points.
- **U** is unknown. First calculate the paired oracle gain from the four outputs, counting each baseline failure rescued by any arm once. Its upper confidence bound below M ends this family.
- A crossover beating both constants with lower bounds above M supports dynamic coding. A post-switch effect bounded within ±3 points favors the initial-trajectory account. Otherwise strengthen once at 16K and .60, then park unresolved.

Estimate 12–24 GPU-hours initially from recent generation timings, staged below 64. If successful, derive head costs from the measured change in update retention at each width and test those predictions before searching.

## 5. Parallel work

Prepare Falcon-H1R and Nemotron forks, packed-state parity checks and GPU profiling. Keep low-rank and alternative basis codecs secondary given opposite rotation results. Full feedback needs a charged buffer. Eviction conflicts with the current unit restriction.

Requirements:

- 2026-12-18 — “그니까 정답률 자체를 쓰면 벤치마크에 너무 종속적이 잖아” — Accuracy judges held-out predictions only.
- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Fixed peak memory and genuine gradual compression.
- 2026-12-28 — “dynamic state mixed precision 만의 보정식이 기여점이 될건데 휴리스틱 베재하고 논의해서 프로세스 밟아봐 기존 연구도 참고하고” — Test the mechanism before deriving the correction.
- 2026-12-28 — “그니까 정답률에 대한 근본적인 분석을 반영해서 해결책을 제안해야지 accuracy 만 보는게 아니라 토큰 로짓 등 모든 걸 고려해서” — Measure state updates, logits and generated behavior together.
- 2026-12-29 — “토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까” — Keep head-level decisions.
- 2026-12-29 — “당연히 그에대한 trade off도 고려해야하고” — Check retained content alongside completion.
- 2026-12-30 — “배분 전체 점수가 효과가 있나? 그럼뭐 예측기를 쓰면 되는데 actquant 처럼” — Reconsider learned search when its target predicts generated outcomes.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Connect dynamic state coding to the allocation criterion.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Prepare independent Mamba-2 tests.
- 2026-12-31 — “지금 실험에 병목이 있나? 커널 패킹 최적화 작업도 계속 병행해 여기에 빠지진 말고” — Keep engine optimization parallel.
- 2027-01-01 — “GGA+PW + KV 고정 배분 는 재지 마셈” — No new fixed-split runs.
- 2027-01-01 — “제미나이 사용 중지” — No Gemini use.
- 2027-01-01 — “80%까지는 당장 재지 말고, 점수 부분에서 gap 이 없나?” — Restrict tests to .50/.60 and address the score reversal.
- 2027-01-01 — “그리고 아직도 태스크는 수학 퍼즐이 다인가? 저번에 설정하지 않았나 ?” — Include KOR logic from the first comparison.
- 2027-01-01 — “w4로 잰다고 크게 달라지나? 왜 score 나 state dynamic mixed precision quant에 대한 근본적인 원인 해결책에 대흔 프로세스를 안밟지?” — Quantify the reference’s limits and propose a causal test with explicit stopping criteria.