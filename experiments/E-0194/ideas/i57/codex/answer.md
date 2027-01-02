## 1. What the user wants

Find a mathematically grounded score and search method for dynamically shrinking KV and recurrent state under fixed memory, and a better state quantizer for that process. Demonstrate both through natural long-generation accuracy at equal measured peak memory, across hybrid architectures.

The user doubts that another approximation to KL will solve the problem. They also questioned scoring failure to finish directly. Explain how quantization changes reasoning, derive a decision from that explanation, and test it. Keep the existing widths, tasks and budgets.

## 2. What the evidence establishes

| Approach | Evidence and limit |
|---|---|
| Progressive allocation | Step 420, Qwen3.5-4B W4, .50, MATH, ZebraLogic and KOR, 4–16K, matched peaks. The joint method beats [PM-KVQ](https://arxiv.org/abs/2505.18610) with five-bit state by 5.53 points [2.52, 8.62], principally through additional usable tokens. This establishes a system advantage. |
| Gradient, distortion and measured sensitivity | Step 235, eight state perturbations on 160 puzzles, replay KL ranks damage at .905, entropy .762, gradient .05. Yet step 396’s fresh KV-order advantage is 1.25 [−1.4, 3.9]. Step 406’s three schedules average 60.7, 60.5 and 60.8. Their largest observed mean difference is 0.3 points. |
| Personalized search | Steps 415–416 find no reproducible preference from early prices or previous draws. The two-schedule chooser still admits 6.5/3.8 points at 4/8K. Step 427’s four-order chooser can recover only 0.75 [0.12, 1.50] among jointly finished answers. KOR’s corresponding upper limits reach 6.7. |
| Agreement and stopping | Step 425 gains 7.1 points in agreement, largely through completion. Step 426’s common-deadline accuracy difference is zero [−4.0, 3.8]. Only 26 items finish all four answers at 16K. Neither establishes a content score. |
| State storage | Feedback, rescaling, rotations, delayed writes and stochastic rounding received mostly short replay tests. Step 431 finds 47% update suppression at four bits, but none of 77 slow heads reaches four bits before token 9,984 in the actual 8K schedule. Step 432’s eight-bit rescue upper limits are 0.50 points on maths/puzzles and 2.16 on KOR. Corrected 433 leaves KV-only rescue open at 4.88/5.29. |
| Transfer | Nemotron and Falcon replay establishes codec effects, not accuracy. Falcon’s 109-puzzle head-order pilot admits six points of improvement. Counter tasks reward delayed writes while reasoning tasks penalize them. |

Those intervals constrain the tested contrasts. They cannot bound new methods. Step 424’s extra 308 tokens recover only 1.84 observed points averaged across tasks. W4 accuracy is likewise no ceiling.

## 3. The problem worth solving

**Does quantization change which reasoning paths the model enters, or its ability to use an already generated path?**

The investigation repeatedly optimized reconstruction before establishing which errors matter. Nine-write rounding reduces KL substantially yet loses seven accuracy points and eight completion points at 8K .50. Step 436 contradicts accumulated signed read error as the explanation. Step 430 contradicts simple excess retention for this pair.

My hypothesis is that rounding changes early reasoning transitions, leading to histories that remain difficult even with accurate memory. The rival is continuing damage to the memory reader. E-0191’s reader exchanges support the distinction under older static plans.

[Answer Convergence](https://arxiv.org/abs/2506.02536) studies stable decisions, and [Forget Faster](https://arxiv.org/abs/2611.40077) intervenes on recurrent decay. Neither establishes which dynamic compression decisions preserve recoverable reasoning.

## 4. The deciding observation

Run a **history-by-reader crossover** on Qwen W4, 8K .50. Use every-write and nine-write rounding, identical joint cuts, slots, sampling and memory limits. Generate paired histories until the first state cut. Rebuild each history from the prompt under both codecs, replaying every scheduled cut. Continue naturally with coupled random draws. Preserve early completions unchanged. Verify same-code replay reproduces original tokens.

Use 200 maths/puzzle items plus 208 KOR items, four draws, four cells. Report task-balanced accuracy, completion, and results by original output length. Bootstrap paired items. Maximum cost is 6,528 full-generation equivalents plus replay, reduced by shared prefixes.

With higher accuracy positive, estimate the average benefit of changing history and of changing reader separately. Require a lower 95% bound above three points for the winning mechanism and an upper bound below three for its rival. A large interaction rejects both simple accounts.

If history wins, score candidate joint schedules by the probability that independently generated prefixes yield the same natural answer under a common restored reader, on separate unlabeled calibration items. Search whole feasible schedules by that probability. If reader wins, prioritize preserving updates during the damaging interval and test selective matrix folding against uniform folding at identical bytes. Neither proposal earns credit without a prospective accuracy win over the existing queue and simple delayed allocation.

**M = 3 accuracy points. U is unknown** for either new method. Seven points measures a regression, not recoverable gain over the incumbent. The crossover is the smallest causal test before building either. If unresolved, repeat once at 16K, then park.

## 5. Parallel work

Prepare Falcon replay parity, packed throughput accounting and independent calibration splits. Defer eviction, learned reward policies and steering because they respectively change the action space, require additional supervision or alter generation. Keep published feedback and stochastic rounding as charged controls.

Requirements:

- 2026-12-18 — “그니까 정답률 자체를 쓰면 벤치마크에 너무 종속적이 잖아” — Keep accuracy out of calibration.
- 2026-12-19 — “같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨” — Require packed memory and throughput accounting.
- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve the dynamic joint budget.
- 2026-12-26 — “출력을 끝내지 못한다 자체로 어떤 score 나 탐색 방법을 만드는 건 좀 휴리스틱할 수 잇음 물론 그게 중요한 원인일 순 있겠지만 어떤 근본적이고 수학적인 모델링 같은게 제얀되어야 함” — Separate causal history and reader effects before proposing a score.
- 2026-12-26 — “그니까 강제로 끊는게 의미가 있나? 원본 모델 출력 길이 별로 나눠서 보기는 하나” — Use natural answers and original-length groups.
- 2026-12-27 — “breath kv 는 지금 잴이유가 있나? 나중에 토큰단위로 했을때 재면 되지 않나?” — Defer eviction.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Tie both methodological contributions to the deciding observation.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Prepare cross-architecture replication.
- 2027-01-01 — “GGA+PW + KV 고정 배분 는 재지 마셈” — Exclude that arm.
- 2027-01-01 — “80%까지는 당장 재지 말고, 점수 부분에서 gap 이 없나?” — Focus on .50.
- 2027-01-01 — “그리고 아직도 태스크는 수학 퍼즐이 다인가? 저번에 설정하지 않았나 ?” — Include KOR.
- 2027-01-02 — “ㄴㄴ v 내리는 거 하지마셈 급한거도 아닌데 그니까 성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지.” — Preserve the existing precision menu.
- 2027-01-02 — “KL 말고 다른 방향으로 가능한지 다른 모델들과 논의해서 프로세스 밟아봐” — Offer a non-KL hypothesis for joint review.
- 2027-01-02 — “그니까 우리 목표 기여 부분에 대해서 계속 관련 연구 찾아서 근본적인 gap, hypothesis, solution, method 찾는게 유일한 진행상황임 계속 프로세스 밟아” — Connect published work, the unresolved mechanism, falsification and conditional methods.