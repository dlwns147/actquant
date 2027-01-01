# Proposal B

# Which problem to work on now

## 1. What the user wants

When quotes conflict, the later one counts. The user wants two things:
- **A score and a search of our own.** They decide how KV heads and state heads are lowered one at a time as the output grows under a fixed memory (12-27 17:48, 12-28 06:13).
- **A state quantizer that still works while widths fall** (12-30). Both must hold for hybrid models in general (12-31).

What the user ruled out:
- heuristics, and accuracy used inside the score (12-28 21:44);
- ending or output length as the axis of the cause (12-26, 12-29);
- grouping units (12-27 19:33) and token positions (12-29 23:41);
- forgetting, unless it is shown to be general;
- the GGA+PW + fixed-KV arm (01-01 00:58);
- caps of .70 and .80 for now;
- a memory pool shared across texts: "나중에 확장할 일" (12-28 10:46).

The task set is fixed: maths, puzzles and KOR logic (01-01 18:03). The latest ask (01-02 02:05) is why each contribution fails: a mechanism with numbers and a test that could refute it.

## 2. Kinds of approach and what the results can say

- **Additive per-unit prices plus a greedy queue.** This covers ours, GGA, PM-KVQ, STEPQuant and MultiAlloc. It was run heavily on Qwen3.5-4B, 200 items × 2–4 draws a cell.
  - Our state-head price lost to GGA's published cost (step 383: −3.75 [−6.6, −0.9]).
  - The claim for our KV price was withdrawn (396: +1.25 [−1.4, 3.9]). It beats a random head order (397: +3.8), mostly through texts that finish.
  - Order tests ended at step 406 with intervals of about ±4.4. So order effects up to about 4 points are not excluded; the scope is too small to say "no effect".
  - The forecasts miss the dearest heads by 34–44× (r4168), and squared error does not order state codes (410e).
- **Timing: cut one unit only when memory requires it.** The content gain is shown on Qwen (+2.5 and +6.5, steps 393 and 399) and on Falcon-H1R (+4.3, step 398). This is where the content gain of "our method" comes from.
- **The lead over PM-KVQ comes from reach.** Reach means how many tokens fit before the memory wall. Inside each rival's own length limit, the gaps are +1.2 to +7.5, and only one is clear of zero (pool202). The lead is equal at measured peak only at 4K and 8K at the .50 cap (r5362, r5371). It rests on one model, with rivals ported by us.
- **State codec changes.**
  - Rounding once in 9 writes (published) removes 58–70 % of the KL. But it loses −3.0 [−6.0, 0.0] on the main tasks, all of it maths texts that end later (399d).
  - Every correction of ours failed: steps 410, 412, 417 and 418.
  - A rotation on the read axis passed on Nemotron's KL but was 2.2× worse on Qwen (r4225).
  - One value channel per head holds about half the rounding error, because the codec sets its scale per column (410f).
- **Whole-plan surrogate (AMQ style).** I found no answer-scored run of it. A score per text is dead (416), and no text effect was found (415).
- **Memory shared across texts.** This is files only (pool413b): texts cut by memory drop from 28–43 % to 0 % at the same total. It is the largest lever on file, and the user has set it aside.
- **Eviction (BreadthKV, ARKV).** Deferred by the user to the token stage.

A live search found no published per-step split of memory between KV and recurrent state beyond [2611.38968](https://arxiv.org/pdf/2611.38968).

## 3. The problem worth solving now, and its cause

**Under the present caps, menu and tasks, the score and the search have almost nothing left to win.** "Nothing lowered" is the best content any plan can reach with our starting codes.
- **At .60:** nothing lowered minus the method is −1.17 [−4.08, 1.75] (step 407).
- **At .50, counting texts that end inside the wall:** +0.83 [−1.96, 3.67]. The misses there are texts longer than the memory holds at the floor widths, not texts that the cuts made longer.
- **Counters:** the gap is +1.0 on Qwen and +0.67 [−0.46, 1.90] on Falcon.

The content that is lost sits in the starting codes instead. On counters, the uncompressed model leads the 8-bit, every-write state by +4.7 to +7 points (steps 399 and 402), and no cut order can reach that.

**Mechanism, as the records support it:**
- The damage of single units is close to additive and smaller than the noise of 200 items.
- Timing takes the content gain.
- At .50 the floor bytes per token set the reach, whatever the order.

**Rival account:** the room exists but this instrument cannot see it. The KOR cell at .50 is still open: nothing lowered leads by +2.88 [−0.24, 6.01]. But that number includes reach, because it was not computed inside the wall.

## 4. The observation that separates the two

Compute the KOR-logic part of step 407 at .50: for each item, count "nothing lowered" as right only if the text ends inside the method's own wall for that item. Then pool it with the maths and puzzle cells of step 407 at equal weight per task, as mk409 does. This uses the stored texts and walls, costs 0 GPU-h, and takes about an hour.

- **M = 3 points** (the project's bar).
- **U:** 3.67 from the present cells (upper end of step 407 at .50), and 1.75 at .60.
- **If the pooled upper end is below 3:** the score-and-order line (contribution 1) is closed on the set tasks at both caps. Only a lower floor cost per token, i.e. the state or KV code (contribution 2), can move answers.
- **If it is 3 or more, with a point estimate of 1.5 or more:** build the ceiling that is owed since 12-31 05:06. That is a queue whose every next cut is the unit with the smallest measured KL per byte on the text's own continuation (fork at each cut, the 8 cheapest candidates by price), run on KOR at .50, 208 items × 2. About 12 GPU-h. Its lead over the method ends contribution 1 if its upper end is below 3.

A whole-plan surrogate, the kind nobody here has run, falls under this same ceiling: it is closed whenever U < M.

## 5. What can run beside it, whatever the outcome

- The measured peak for the .60 cells and for 16K. Only 4K and 8K at .50 are measured.
- The step 407 ceiling on Falcon-H1R, on the main tasks, for generality.
- A test of the loud-channel cause on the main tasks: a scale per value row, at the same bytes, in the every-write code. This is the one codec cause on file (410f) that has not been repaired at answer level.

Question for the user: since sharing the memory across texts is the only measured lever that removes the wall (28–43 % of texts cut → 0 %), may it come in now, instead of later?

Requirements:
- 2027-01-02 02:05 "안되는 근본적인 원인이 뭔데?": section 3 gives the mechanism with its numbers, and section 4 gives the test that could refute it.
- 2027-01-02 02:04 "큰 기여가 아니잖아": V at 1 bit and other menu tweaks are not recommended.
- 2026-12-30 20:29 contributions 1 and 2: the test decides which of the two can still move answers.
- 2026-12-31 02:27 "다른 하이브리드…": a Falcon-H1R ceiling runs beside.
- 2026-12-27 17:48 "어떻게 점진적으로 낮추느냐가 기여": the measured-damage ceiling queue is kept for the case where room is found.
- 2026-12-28 21:44 "정답률을 직접 사용하는방법": accuracy appears only in the verdict; the ceiling queue uses KL.
- 2026-12-26 01:41, 2026-12-29 15:1x (ending is not the axis): "ended inside the wall" is used as a count of what can be compared, not as a score.
- 2027-01-01 18:03 (task set): KOR logic is in the observation.
- 2027-01-01 17:38 (no .70/.80): only .50 and .60 are used.
- 2026-12-28 10:46 (shared pool later): asked as a question, not started.
- 2026-12-29 23:41 (no token positions): the units stay single heads.


# Proposal C

# Lead's own answer, before reading the others (01-02 02:1x)
WHY CONTRIBUTION 1 FAILS. A score chooses among plans; its worth is the spread of damage between plans at equal bytes. (a) The END is forced: at the cap of .50 a text reaches (cap - floor) / (bytes a token at 2 bit) tokens whatever the order; 617 to 674 of 768 heads and all KV are at 2 bit there. Orders differ only in WHEN a unit falls. (b) What the falls cost in all is small (+0.83 [-1.96, 3.67] points inside the reach, -1.17 at .60; counters -0.1 to +1.0 lines; Falcon +0.7), and an order can only redistribute that. So U < M by construction of the setting, not by a bad gradient. In older runs a static plan at 7 MB showed large differences between plans, because there the end was chosen, not forced.
WHY CONTRIBUTION 2 FAILS. Each write adds rounding noise e_t to the matrix, carried on by the decay: the built-up error is the sum of decayed e_t, so it goes with the number of roundings; at one cadence and byte count the noise of one rounding is bounded from below, and the three repairs at the same cadence gave .92 to .99. Fewer roundings .42, published. And the reduced error does not reach the main answers (start codes +0.42 there; once in 9 -3.0), since those tasks are right whenever a text ends. On counters it does (+3.5 lines).
COMMON ROOT: in this setting and on these tasks the loss that a better score or state code could win back is close to nothing. The two contributions need a setting where the end allocation is a choice AND its damage shows.
TEST: step 421 (frozen before output): the spread between units at V 3 > 2 (forced, cheap) against V 2 > 1. If a measured best half beats a random half by 1.5 x at 2 > 1 and not at 3 > 2, (a) holds and a score has work once the menu goes lower; if not, units are alike and contribution 1 is dead also there.
THEN: with room, one price over state bits, V below 2 bit (and key rows if allowed), in answers against the plain order on the same menu. NOT: more peak rows, more cadence repairs.
DOUBT: the decision of 12-27 to fix the menu's floor and the lowest caps together; that made the allocation forced.


# Proposal A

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


