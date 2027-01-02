## Recommendation

Pursue contribution 1. Test whether compression changes **the model’s ability to distinguish unfinished work from work it has already done**. This would give us a score outside the KL family and a reason to change the joint allocation.

The user wants a method that improves dynamic KV and state compression within the existing memory limits. The measured advantage over published methods is real. Step 420 earned 54.8% against 49.3% for PM-KVQ with five-bit GGA+PW at matched peak memory. Most of that advantage comes from fitting more tokens. It establishes the value of dynamic allocation. It leaves the choice of score and state code unresolved.

### Why progress stalled

We repeatedly selected methods by how accurately they reproduced an existing trajectory. The strongest evidence against that approach is a reversal that survives changing the trajectory.

- Coding once every nine writes (W9) reduced KL to 42% of every-write coding (W1) under falling widths. Even on its own generated text, W9 scored better. Yet it lost 7.0 accuracy points [3.5, 10.5] at 8K, .50.
- On counters, W9 kept the requested program going 51 and 99 lines longer at .50 and .60. Before either program failed, accuracy differed by −0.2 and +0.4 points.
- The overlooked result is E-0187, steps 6a–6b. On ZebraLogic, compression added 46 repetitions of already correct facts per text. After the grid was solved, changing subsequent state writes alone added 1,422 tokens [1,091, 1,743]. Changing KV history added 3 [−246, 247].

My hypothesis is that a code can preserve an ongoing procedure while impairing the transition to the next procedure. That helps a counter and hurts a solver that should move from checking to reporting. The evidence supports this explanation more strongly than simple loss of accumulated knowledge. Its transfer to the present falling widths remains unproved.

### One test first, using saved files

Run a streaming CPU analysis of step 399d and 429, using `E-0187/code/textfail187.py` for Zebra extraction and `E-0194/code/lost429.py` for counters.

Compare W9 with W1 at 8K .50, all four draws. Use exact state, W1, W9 and rolling writes at unchanged widths as controls. Preserve item and seed pairing within each experiment. Never pair across the different batch sizes.

For each Zebra trace, record the first complete grid consistent with every clue, using the puzzle constraints without consulting the answer key. Count subsequent repetitions of unchanged house–attribute assignments per 1,000 tokens, through the common memory limit. Report first-grid attainment separately. On counters measure repetitions of an already emitted line index and premature departures from the prescribed sequence.

The hypothesis predicts **more redundant checking but fewer premature departures under W9**. Ordinary memory loss predicts fewer completed grids and more wrong assignments. A direct change in stopping probability predicts unchanged checking rates after reaching a valid grid.

Resample items 20,000 times as in step 429. Kill the proposed explanation if the upper 95% limit on W9’s excess checking rate is zero or below, or if its excess failures occur entirely before a valid grid. If uncertain, use the saved .60 comparison once, then park it.

**M = 3 accuracy points**, the investigation’s existing decision threshold. **U = unknown.** Calculate the ceiling for this specific repair first from the fraction of W1 failures with a valid grid already present before the wall. Each can return at most one answer. Use the upper confidence limit and the task’s actual weight. Below three points, retire this repair. The old 25/546 result in `E-0187/step6a_text.md` gives 4.58 points on that older Zebra sample only.

### Method if it survives

On independent calibration problems with mechanically specified operations, estimate the probability of repeating a completed operation or abandoning an incomplete one after each candidate cut. Choose

\[
u^*=\arg\min_u
\frac{\Pr(\text{invalid next operation}\mid\mathrm{cut}\ u)
-\Pr(\text{invalid next operation}\mid\mathrm{unchanged})}
{\text{actual bytes released by }u}.
\]

Use paired continuations from the same stored prefix, equal weight per calibration problem, current legal single-head cuts, and the existing memory trigger. No length reward, fitted threshold or answer labels. Test the causal prediction by exchanging the code **after** a completed operation from identical prefixes, before building a price table. Failure there ends the hypothesis. A surviving method must beat the plain published-order queue at matched peak and report calibration cost, throughput and transfer across tasks and hybrids.

### What to leave behind

The 14:15 decision overgeneralized the ceiling for four saved orders. Step 427 bounds their finished-answer selection. It cannot bound changes to the generated trajectory.

The surveys’ lost-update score, longer propagation horizon and eight-bit waiting buffer already have negative evidence or are implemented. Keep sink removal and entropy timing deferred. The preliminary signed-error result also points the wrong way. Agreement at a common deadline remains inconclusive.

Owed 93 precedes new answer trials. None precedes this file test. Keep 104 before Falcon GPU work and 83 before a large counter experiment. Defer 25, 35, 44, 49, 58, 97 and 105 to their original conditional claims.

The nearest threat is [How Compression Breaks Long Chain-of-Thought](https://arxiv.org/html/2612.11997v1), which already separates dilation from collapse and tests loop initiation. [DITTO](https://arxiv.org/abs/2206.02369) already studies repetition reinforcement. Neither establishes a joint allocation price for preserving valid procedural transitions. [PACE](https://arxiv.org/abs/2610.29545) already owns periodic coding. The strongest practical comparator remains the existing joint schedule with [GGA+PW](https://arxiv.org/abs/2610.39931) and [PM-KVQ](https://arxiv.org/abs/2505.18610) orders, including owed 93’s independent reconstruction.

Requirements:

- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve the fixed cap and dynamic joint cuts.
- 2026-12-26 — “출력을 끝내지 못한다 자체로 어떤 score 나 탐색 방법을 만드는 건 좀 휴리스틱할 수 잇음 물론 그게 중요한 원인일 순 있겠지만 어떤 근본적이고 수학적인 모델링 같은게 제얀되어야 함” — Score procedural errors without rewarding early termination.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Target the first contribution directly and distinguish it from existing codecs.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Require cross-architecture validation before claiming generality.
- 2027-01-01 — “GGA+PW + KV 고정 배분 는 재지 마셈” — Exclude new fixed-split runs.
- 2027-01-02 — “ㄴㄴ v 내리는 거 하지마셈 급한거도 아닌데 그니까 성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지.” — Keep the existing widths and improve the decision rule.
- 2027-01-02 — “KL 말고 다른 방향으로 가능한지 다른 모델들과 논의해서 프로세스 밟아봐” — Propose a behavioral score for independent review outside the closeness family.
- 2027-01-02 — “그니까 우리 목표 기여 부분에 대해서 계속 관련 연구 찾아서 근본적인 gap, hypothesis, solution, method 찾는게 유일한 진행상황임 계속 프로세스 밟아” — Connect prior work, a measured gap, competing causes, a falsifiable test and an allocation method.