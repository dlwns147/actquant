**The main mistake was assuming that preserving the model’s predictions and preserving its ability to solve a problem are the same objective.** The records now contain direct evidence against that assumption. I would pursue contribution 2 first, using a different model of recurrent quantization error.

### 1. Why the score and search keep failing

Three effects have been confused.

- **The available choices converge.** At .50, all 64 KV units and 617–674 of 768 state heads eventually reach two bits. The order changes how long they spend there, but cannot move the final memory limit. Three substantially different schedules scored 60.7, 60.5 and 60.8% (r5263).
- **The score predicts the wrong quantity.** Our state ranking reduced prediction divergence substantially. GGA’s divergence was 1.70 times ours, yet GGA earned 3.75 more accuracy points at 8–16K (steps 383, 387). This reversal survives changing the write rule.
- **The ranking still matters.** Shuffling KV heads costs 3.81 points (r5169). The evidence supports distinguishing sensitive heads, while the additional advantage over competent published rankings remains unproved.

The rival explanation is that a better search could exploit interactions between KV and state. The measured interaction accounts for .003 and −.023 of total divergence (r4095). More importantly, on Falcon, our ranking reduced divergence to .624 of GGA’s yet lost 0.92 points on counter accuracy (r5197). Improving the existing objective is unlikely to solve this.

The W4-only comparison cannot establish an upper bound on another allocation. Neither can the absence of cuts.

### 2. Why state quantization keeps failing

Write the accumulated state error as

\[
e_t=A_te_{t-1}+r_t,
\]

where \(A_t\) propagates old error through decay and erasure, and \(r_t\) is the new rounding residual. Repeated rounding can introduce persistent directional error or approximately independent noise. Their remedies differ.

On Falcon, randomizing residual signs leaves .025 of excess divergence, stochastic rounding .031, and resetting every 16 folds .003 (step 360). On Nemotron the corresponding figures are .458, .773 and .050. On Qwen, stochastic rounding of stalled entries makes divergence **25.8 times worse at four bits** (r5149).

Our mistake was treating a width as determining the appropriate rounding rule independently of the error already present. We have also mistaken the largest residual for the most important one. One value channel carries 51–55% of squared rounding error, but correcting the newest write increases divergence to 1.544 times baseline (r5301, r5290).

The strongest competing explanation is ordinary independent rounding noise. It predicts little benefit from reversing residual signs at unchanged magnitude. Persistent bias predicts a large benefit concentrated in certain heads and width histories.

### 3. One deciding test

**Measure whether the error inherited at a width reduction changes which rounding rule wins.**

Use Qwen3.5-4B W4 and Falcon-H1R-7B, their recorded .50 schedules, exact KV, and the eight held-out calibration texts used for the corresponding state diagnostics. Replay identical inputs. At every downward transition, cross two factors in four arms:

1. Retain the actual incoming state or replace it with the exact recurrence on the same inputs immediately before the cut.
2. Use nearest or stochastic rounding thereafter, retaining the same eight PW slots and write frequency.

The exact replacement is diagnostic only. Record per-head squared read error against exact recurrence through the next transition, and whole-model divergence separately. Evaluate the ratio of stochastic to nearest error under each incoming condition. Bootstrap by text.

The proposed mechanism requires a **reversal of the preferred rule** between incoming conditions, with both paired 95% intervals excluding one. If neither model shows a reversal, retire history-dependent rounding. If both show it, build the method. If only one does, require replication on Nemotron before claiming generality. An inconclusive result gets one larger calibration set, then is parked.

The resulting method would replay each head’s actual succession of widths offline, choose its rounding rule at each transition by minimum accumulated read error, and compile those choices into the existing schedule. No extra persistent state is needed. Compare against both uniform rules and the best rule chosen separately by width without history. Measure packed throughput.

**M = 3 accuracy points**, the existing adoption threshold. **U is unknown.** The cheapest useful measurement after the mechanism passes is the paired union of correct answers from those policies on identical sampled prefixes. Its excess over the strongest uniform policy bounds selection among those policies only. Below three points, stop that lever. Otherwise test the locked method on fresh MATH, ZebraLogic and KOR logic at equal measured peak, with counters separately.

### 4. What to stop

The January 2 decision to make one-bit V the main next question lost its reason. Keep its inexpensive diagnostic secondary. Step 419 also cannot identify a post-cut causal effect because its arms inherit different histories.

Owed 93 precedes any new allocator accuracy claim. Owed 25 remains necessary before declaring head selection exhausted. Finish 35 where applicable. Owed 26, 44, 49, 58 and 83 do not precede this diagnostic.

[LeapQuant](https://arxiv.org/abs/2609.38166) already defers quantization across windows. [GGA+PW](https://arxiv.org/abs/2610.39931) already allocates head widths and buffers writes. Neither establishes the proposed conditional rounding decision. [PM-KVQ](https://arxiv.org/abs/2505.18610) with GGA+PW is already compared. The missing strongest simple rival is owed 93. A contribution requires beating it, alongside the best uniform codec.

Requirements:
- 2026-12-19 — “같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨” — Compile rounding choices offline and measure packed throughput.
- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve fixed memory and actual falling-width schedules.
- 2026-12-29 — “토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까” — Retain head-level decisions.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Diagnose both failures and prioritize a new state quantization mechanism.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Require cross-architecture evidence.
- 2027-01-01 — “GGA+PW + KV 고정 배분 는 재지 마셈” — No new fixed-split arm.
- 2027-01-01 — “80%까지는 당장 재지 말고, 점수 부분에서 gap 이 없나?” — Use .50 and identify the objective reversal.
- 2027-01-02 — “해도되는데 큰 기여가 아니잖아” — Keep one-bit V secondary.
- 2027-01-02 — “왜 내가 설정한 기여에 대해 회피하는 거지? 안되는 근본적인 원인이 뭔데?” — Separate measured causes from the remaining hypothesis and specify how to reject it.