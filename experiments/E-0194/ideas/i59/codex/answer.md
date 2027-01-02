## Work on what a quantized write changes in the subsequent computation

The missing contribution is a way to choose **which state writes and KV cuts preserve the ability to solve the task as memory fills**. There is evidence that preserving the numerical state better can make this ability worse. That gives both the score and the state quantizer a concrete problem to solve.

### What the evidence establishes

- **Allocation.** [PM-KVQ](https://arxiv.org/abs/2505.18610) progressively lowers KV precision and allocates it by block sensitivity. On W4 Qwen3.5-4B at .50, the joint queue beats its strongest tested fixed-state version by 5.53 points [2.52, 8.62] across MATH, ZebraLogic and KOR logic at matched measured peaks (420). More answers fit. Against the simpler policy of starting at five state bits and exhausting KV cuts first, the joint queue loses 4.5 points at 4K and wins 4.9 at 8K (406). The two-length average conceals a decision worth learning.
- **Sensitivity and search.** [GGA+PW](https://arxiv.org/abs/2610.39931), gradients, measured perturbations, propagated residuals, entropy, JSD and whole-plan KL have extensive tests. The proposed KV ranking beats permutation by 3.81 points at 8–16K, but beats plain layer order by only 1.25 [−1.4, 3.9] on new draws (396–397). Eight supplied texts on Falcon or Nemotron establish numerical rankings only. Interaction matrices, path gradients and evolutionary search cannot establish that their objective orders answers.
- **Other scores.** Closing probability failed to transfer from forced to free generation (6–13). Two-draw agreement mostly measured completion (425). At the common deadline, 54% of 16K answers exceeded the extraction allowance, leaving 26 fully observed items (426). A perfect selector among four saved orders could recover only 0.75 [0.12, 1.50] content points on finished 8–16K texts (427). The corresponding KOR upper limits reach 6.7. Two-schedule item selection still allows 6.5/3.8 points at 4K/8K (415). Neither closes whole-policy search.
- **State coding.** Periodic writes, stochastic rounding, compensation, alternative scales and buffered residuals have been tried. [Published rounding work](https://arxiv.org/abs/2612.29580) identifies stalled updates. Here the fixed-width replay loses 47% of slow-head updates at four bits, but none of those heads reaches four bits before token 9,984 of roughly 11,300 (431). Restoring eight bits gives at most +0.50 points on 8K maths/puzzles and +2.16 on KOR by the reported intervals (432). Corrected KV-only upper limits are +4.88/+5.29 (433). Falcon’s exact-state advantage over stochastic rounding reaches only +0.56 on counters (435). These bound particular repairs.

### The deciding observation

Coding once in nine writes reduces KL to 0.384 times every-write coding (417), yet loses seven accuracy points at 8K .50 across four draws. On counters it keeps the program running 51 lines longer (429). Summed read error also predicts the wrong order (436).

**Hypothesis:** early write errors change what the model subsequently tries to do. The rival is that the late, narrow state directly damages execution. Step 419 compares histories already changed by the early rule. It cannot separate them. [Fixed-trace replay](https://arxiv.org/abs/2608.01631) likewise removes precisely this feedback.

Run one crossed experiment:

1. Use Qwen3.5-4B W4, .50, existing 4K and 8K joint and five-bit-first schedules. Keep the same KV representation for fresh and narrowed rows throughout (439). Match measured peak, slots, sampling and memory deadline.
2. For each schedule independently choose every-write or once-in-nine coding before and after its first state reduction. At the boundary preserve the represented state and pending writes exactly, verify identical prefixes within each early-rule pair, then generate freely. Include all early finishes.
3. On independent, automatically graded calibration problems, score each complete policy by its probability of producing a correct answer within memory. Estimate the effect of switching from paired continuations. Choose the highest-scoring policy per budget. This tests a **direct task-return score**, outside distribution matching. Compare against choosing by completion alone, KL and the better simple schedule. Lock choices before fresh judging.
4. Judge 200 maths/puzzle items per length and 208 KOR logic items, two draws, plus 100 counters. Report taskwise accuracy, completion, first program failure, operations, peak and tokens/s. Eight policies cost 9,728 main generations plus calibration and 800 counter generations. Reuse identical existing arms where verified.

Set **M = 3 accuracy points**, 1.9 counter points. **U is unknown** for the crossed policies. Even the crude 8K ceiling is 100−60.5 = 39.5 points. Estimate paired 95% intervals. An early-only or late-only loss with upper magnitude below three retires that explanation at useful scale. Report the interaction separately. Retire the selector if its gain over the strongest simple choice has upper limit below three. Require a lower limit of three to adopt it. Otherwise allow one larger test, then park.

In parallel prepare blind proposals, independent calibration generators and Falcon replication. Defer learned policy predictors until direct return transfers, and token eviction, shared pools and extra forgetting because they change the decision or confound allocation with shortening.

Requirements:

- 2026-12-19 — “같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨” — Charge operations, throughput and actual memory.
- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Test genuine falling widths at fixed peak.
- 2026-12-29 — “당연히 그에대한 trade off도 고려해야하고” — Measure correctness and continued execution alongside completion.
- 2026-12-30 — “배분 전체 점수가 효과가 있나? 그럼뭐 예측기를 쓰면 되는데 actquant 처럼” — Establish whole-policy predictive value before fitting a surrogate.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Test the score and state coding together.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Prepare independent hybrid replication.
- 2027-01-01 — “GGA+PW + KV 고정 배분 는 재지 마셈” — No new fixed-split runs.
- 2027-01-01 — “80%까지는 당장 재지 말고, 점수 부분에서 gap 이 없나?” — Use .50 and investigate the score.
- 2027-01-01 — “W4만 적용하고 상태와 KV는 원본 그대로 둔 기준 행을 수학·퍼즐에서 재도 될까요?  <- 왜 믈어보는 거지? 그리고 아직도 태스크는 수학 퍼즐이 다인가? 저번에 설정하지 않았나 ?” — Include KOR logic.
- 2027-01-02 — “ㄴㄴ v 내리는 거 하지마셈 급한거도 아닌데 그니까 성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지.” — Keep the established widths.
- 2027-01-02 — “KL 말고 다른 방향으로 가능한지 다른 모델들과 논의해서 프로세스 밟아봐” — Propose direct graded returns for joint review before implementation.
- 2027-01-02 — “그니까 우리 목표 기여 부분에 대해서 계속 관련 연구 찾아서 근본적인 gap, hypothesis, solution, method 찾는게 유일한 진행상황임 계속 프로세스 밟아” — Tie published work and measured contradictions to a falsifiable mechanism and resulting method.
- 2027-01-02 — “제미나이 정기검토도 사용, 제미나이도 근본적인 제안 시작하게 해봐” — Include Gemini in independent proposals and scheduled review.