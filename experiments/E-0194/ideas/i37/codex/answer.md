## Recommendation

Keep Og as the working method. **Test whether the state should retain its starting precision until memory first fills.** Step 404 did not isolate the value of joint pricing. It changed both the initial state precision and the subsequent allocation order.

The user's goal is an effective, efficient rule for dynamically sharing a fixed memory budget between recurrent state and KV, with a state quantizer suited to falling precision. Neither an arbitrary schedule nor a benchmark-specific way of making answers shorter satisfies that goal.

## What the evidence establishes

- **Falling state precision buys reach.** Step 401 gained 10.0 points over the best fixed state, but only 0.56 [−4.3, 5.6] inside that rival's limit.
- **Delaying unnecessary compression protects content.** Step 399, r5175, moved the same KV cuts to when they were needed and gained 2.68 [1.06, 4.25] counter points. Changing which units fell gained −0.16.
- **The particular prices remain unproven.** Step 396 withdrew the KV ranking claim on new draws. On Falcon, r5197, our state ranking lost 0.92 points despite better KL.
- **The reversal is worth investigating.** Og minus Ol was +6.25 at 8K and −6.50 at 4K. The interaction was 12.75 [4.0, 21.4], discovered after seeing the results. The pooled interval [−4.38, 4.12] establishes neither superiority nor equivalence.

The omitted detail in `curve404.txt` matters. At 8K, Ol actually leads by 2.5 points at 6,000 generated tokens. Og overtakes it late. The final advantage comes entirely from puzzles. The two cells also contain different task mixtures, with 91 versus 25 maths items.

## Competing explanations

My leading explanation is **unnecessary exposure to low-precision recurrent writes**. Ol spends roughly 5,120 versus 1,536 generated tokens at reduced state precision before Og needs any compression. Errors can propagate through subsequent writes and generated words. At short lengths, releasing state bytes early may instead protect KV enough to compensate.

For a state cut at time \(t\), the simplest exposure model is

\[
C_h(t,T)=\sum_{j=t}^{T-1}d_h(j-t),
\]

where \(d_h(a)\) is the measured read damage at age \(a\) following that cut. Moving the cut later removes exposure without spending additional memory while there is slack. This predicts a larger benefit from postponement at 8K.

The rival explanation is that **the late allocation order** matters. Exhausting KV first leaves a concentrated sequence of state cuts precisely when puzzles need to finish. That predicts little benefit from postponing the initial cut alone. Sampling and task composition predict failure to reproduce the interaction independently.

## One test first

Run a paired three-arm experiment on Qwen3.5-4B W4, .50, the original 4K and 8K item sets, 200 items each, two fresh shared seeds, 100 slots, identical every-write codec and sampling.

1. **Og** uses the existing joint queue.
2. **Ol** reproduces `mk404.py`.
3. **Delayed Ol** starts state at 8 and KV at 4. At the first grid boundary where those widths exceed the prompt's budget, apply exactly `G79g5`. Thereafter use Ol's existing KV order and remaining state order. Skip passed widths. Verify identical Ol and delayed-Ol schedules from that boundary onward, identical reach, and token parity with Og before pressure.

Use the existing 128-token grid and byte accounting. Correct the residual terminal-head mismatch across arms. Grade unfinished answers wrong. Bootstrap paired items with seeds together, reporting task-specific results and equal-weight cell means.

Freeze \(M=3\) accuracy points from step 404. The primary contrast is delayed Ol minus Ol at 8K, with its interaction against 4K. Use simultaneous 97.5% intervals for these two contrasts.

- Both estimates at least three points with lower bounds above zero support exposure. Compare delayed Ol with Og before retaining joint prices.
- An 8K upper bound below three kills early exposure as a worthwhile repair. If the reversal replicates, isolate late interleaving next.
- If the reversal disappears, abandon the length explanation. Otherwise allow one larger paired test for unresolved intervals, then park it.

**U is unknown** for delayed Ol. Its first different write can change every subsequent token. The three-arm experiment directly measures the missing effect. For merely selecting Og or Ol by length, the empirical oracle gain over pooled Ol is only \(6.25/2=3.125\) points (`read404.txt`), barely above M and selected retrospectively.

## What waits

The earlier mistake was calling step 404 an isolated test of interleaving. Keep its open verdict. Do not fit a length switch, add forgetting, reopen head ranking, or claim that uncompressed accuracy strictly bounds allocation gains.

Owed 2 precedes an equal-measured-peak claim. Continue 403 and 405 independently. Owed 25 remains necessary before closing head-level search. Owed 83 does not apply to this experiment. The baseline audits remain necessary for publication, without delaying this internal comparison.

[PM-KVQ](https://arxiv.org/pdf/2505.18610) and [Downshift](https://arxiv.org/abs/2612.18060) already delay KV compression. [Joint KV and recurrent-state quantization](https://arxiv.org/abs/2611.38968) studies the shared budget. None establishes when to surrender recurrent precision along this trajectory. The strongest directly tested practical rival is Ol. PM-KVQ with mean-five state is already represented, competitive at .60, with implementation qualifications still outstanding. Downshift merits a later matched comparison because delaying KV is already its premise.

Requirements:

- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Both memories fall dynamically under one cap.
- 2026-12-27 — “KV 먼저, state는 마지막 가 발표된 연구도 아니면 꼭 이겨야 할 대상인가? 우리의 할당 방법이 그렇게 나오면 그렇게 가면 되는거 아닌가” — Accept KV-first if supported.
- 2026-12-28 — “그니까 왜 계속 기존 연구도 아니고 무슨 휴리스틱으로 찾은 걸가져와서 이거랑 비교안되면 기여점이 안된다고 주장하는거지? 단계적으로 낮추는게 의미가 있는게 아니라 어떤 기준을 가지고 state 와 kv를 낮출지를 결정할 수 있는게 우리 기여점이라니까?” — Test a decision derived from actual memory pressure.
- 2026-12-29 — “망각이 일반적으로 효과가 있으면 고려해도 되지 그게 이번태스크에만 들어맞는 역할이면 크게 의미가 없고” — Separate finishing from content and avoid task-specific forgetting.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Keep allocation and state coding as separate research claims.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Require independent hybrid validation before generalizing.
- 2027-01-01 — “GGA+PW + KV 고정 배분 는 재지 마셈” — No new fixed-allocation arm.
- 2027-01-01 — “제미나이 사용 중지” — No Gemini use.