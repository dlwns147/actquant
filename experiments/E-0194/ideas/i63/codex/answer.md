## 1. What the user wants

With weights fixed and memory capped, reduce KV and recurrent-state precision together as generation grows. Deliver two advances, an efficient score and search that chooses the reductions, and a better way to quantize state as precision falls. Explain why each works and test across hybrid architectures.

The user doubts that another gradient or KL approximation, hand-picked heads, more reference measurements or a wider precision menu advances either contribution. The later instruction rules out lowering V below two bits.

## 2. What the work actually established

The joint queue appeared in steps 178–179. It ranks reductions by estimated damage per byte freed and applies them as memory fills. Step 383 replaced the project's state ranking with published GGA+PW after the project's ranking lost 3.75 accuracy points. Every-write coding remains the practical Qwen default.

At half memory, step 420 established a real Qwen advantage over PM-KVQ with five-bit state, 54.8% versus 49.3%, at matched measured peak. More answers finish. But the simple five-bit-first alternatives in step 406 averaged 60.5% and 60.8% across two lengths against 60.7% for the queue. The KV ranking beat permutation, and its claimed advantage over plain layer order failed replication. Step 439 attributed 1.47 of 2.61 counter points from delaying cuts to inconsistent KV encoding.

Keep the dynamic system as a baseline. Withdraw the claim that its prices explain its advantage.

## 3. What to retire and what remains open

Folding nine writes together already appeared in step 299. Steps 317–318 already searched head-specific periods and storage formats. PACE reproduced much of the period law. The new observation is that changing *which* heads fold together changes counter accuracy by 3.75 points. Step 446 corrected the controls to layer matching alone. The 77 are a hand-selected slowest tenth, the 98 came from step 225's puzzle sensitivity experiment. Neither defines a general rule.

Retire both splits. Step 444 lost 7.88 points against every-write coding. Its split-versus-control interval still permits **+4.25**. Step 431's dramatic low-bit update loss barely applies before the actual deadline. Step 447 halved squared error without materially improving KL.

Use the project's provisional **M = 3 accuracy points**, separately 1.9 counter points. Step 427's perfect choice among four orders gained only 0.75 points on jointly finished answers, upper limit 1.50. Step 428's corresponding upper limits reach 6.7. Step 432 excludes three points from simply restoring eight-bit state in its tested cells. None bounds a different codec or schedule. **U over the best practical alternative remains unknown.**

## 4. The missing direction

[OnQ](https://arxiv.org/pdf/2610.29378) is on file. Its training changes weights, but its repetition diagnostic transfers. Repeated tokens rose from 6.7% early to 21.1% beyond 8K in one low-bit model. [BreadthKV](https://arxiv.org/abs/2610.05685) also identifies runaway generation. Neither establishes the cause here.

Own-trajectory KL already picked the worse write rule in step 423. Answer agreement mostly measured finishing in step 425. Earlier forced closing hazards failed to predict free generation. The untested opportunity is to price **recoverable loss of progress during generation** through controlled changes on identical prefixes.

## 5. The next line

Test whether quantized state causes persistent repetition that consumes the remaining budget, against the rival explanation that ordinary difficult reasoning simply takes longer, and stop if removing state error cannot recover meaningful accuracy on affected prefixes.

1. **Saved outputs, zero GPU-hours.** Stream step 399/429's four paired 8K half-memory draws on a CPU worker. Mark the first third nonoverlapping occurrence of an identical 32-token span, following OnQ Appendix A.4. Count every-write failures marked before the deadline, divided by all 800 draws. Even perfect rescue earns at most that fraction. Below 24 failures closes this trigger on this sample. Otherwise proceed. Report paired differences against nine-write and exact-state records separately.

2. **Remove state error, approximately 2–5 GPU-hours.** Replay every marked every-write prefix from the prompt with exact state and unchanged KV policy. Resume with paired random numbers against ordinary replay, same deadline, two draws. Weight recovered correctness by trigger prevalence. Bootstrap by item. Upper 95% limit below three points retires state rescue. If unresolved, double draws once, then park. Repeat with exact KV alone to distinguish causes.

3. **Test the affordable intervention, approximately 3–6 GPU-hours.** For the implicated component, fork identical prefixes into every-write versus nine-write state coding, or joint versus KV-first cuts, preserving bytes and already discarded information. Estimate extra correct finishes per remaining byte-token on calibration items. Compare with choosing the best constant rule. Stop if the upper limit falls below M.

4. **Prospective verdict, approximately 15–30 GPU-hours.** Freeze the rule, test fresh maths, puzzles and KOR at 4K/8K/16K against the strongest calibrated static, progressive and simple dynamic controls. Require three points and a positive paired lower bound at equal measured peak. Report search cost and throughput. Replicate on Falcon before claiming generality.

## 6. Meanwhile

No further head splits, KL-only codec contests, V reductions or reference tables. Have the other models challenge the causal test before implementation.

## 7. Tell the user today

We improved completion under a fixed memory budget, but a simpler allocation rule matched our score across two lengths. We have yet to show that our state quantizer improves final answers over the strongest practical alternative. We will test whether state errors cause recoverable repetition before building another score.

Requirements:
- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Fixed-budget dynamic joint allocation remains the goal.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Both contributions have separate tests.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Require cross-architecture replication.
- 2027-01-02 02:10 — “ㄴㄴ v 내리는 거 하지마셈 급한거도 아닌데 그니까 성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지.” — Preserve the precision menu.
- 2027-01-02 04:24 — “KL 말고 다른 방향으로 가능한지 다른 모델들과 논의해서 프로세스 밟아봐” — Propose a non-KL causal score for joint review.
- 2027-01-02 07:37 — “왜 실험 결과를 읽는데 메모리 3GB나 쓰는거지? 로그인 노드 메모리 다써서 접속이 끊겼잖아” — Stream saved trajectories on a CPU worker.
- 2027-01-02 15:57 — “그니까 우리 목표 기여 부분에 대해서 계속 관련 연구 찾아서 근본적인 gap, hypothesis, solution, method 찾는게 유일한 진행상황임 계속 프로세스 밟아” — Connect published evidence to a falsifiable mechanism before implementation.
- 2027-01-02 19:38 — “가장 느린 77개가 뭐지? 왜 휴리스틱하게 보이지” — Identify and retire the arbitrary cutoff.
- 2027-01-02 21:06 — “의미가 있나? 예전에 진행했던거 아닌가?” — Separate previous folding experiments from the new head-dependent observation.
- 2027-01-02 21:3x — “https://arxiv.org/pdf/2610.29378 onq 등 관련 긴출력 양자화 연구도 참고하고 있나?” — Consult OnQ directly and transfer its diagnostic while preserving fixed weights.