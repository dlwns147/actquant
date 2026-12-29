## Verdict

**Treat the present search as practically saturated, but leave one score error open.** X prices KV damage with an intact recurrent state. The relevant question is whether the *same KV heads* remain dispensable after the recurrent state has lost information.

I would give that hypothesis one inexpensive test before moving to Qwen3.5-9B.

### What the evidence establishes

Three explanations compete.

1. **The search wastes good prices.** Exact optimization saves under 1% of forecast damage. Changing the relative state/KV price by factors of .25, 4 and 8 fails to improve counters. This explanation has little support.
2. **The prices miss which memory supplies information after compression.** Step 275 varies KV precision while keeping the recurrent state exact. It excludes substantial repricing from KV degradation alone. It leaves open repricing caused by recurrent degradation.
3. **There is little recoverable damage by the time the budget binds.** This has the strongest support. At .60, X already matches the uncut reference on counters. At .50, almost-uncut generation evaluated at X's reach gains only 1.5, 3.2 and −3.2 points across lengths. These are useful estimates of room, although an uncut trajectory is no mathematical upper bound.

There is also contrary evidence worth preserving. At .50, X scores 63.3 on counters against 70.6 without cuts. Shuffling KV identities costs only 1.6 points, whereas shuffling state identities can cost tens of points. The seven-point deficit cannot simply be assigned to incorrect KV ranking.

## The remaining test

**Hypothesis.** A recurrent state that loses a binding changes the attention queries and downstream sensitivity of the heads that can retrieve it. A KV cut calibrated before that loss can consequently appear cheap. The rival explanation predicts essentially unchanged rankings even after the state has deteriorated.

For attention output \(o=\sum_i a_iv_i\), a cache perturbation produces

\[
\delta o=\sum_i a_i\delta v_i+
\sum_i a_i(v_i-o)\frac{q^\top\delta k_i}{\sqrt d}.
\]

Both \(q\) and the downstream adjoint depend on the preceding recurrent computation. An exact-state calibration can therefore misprice a KV cut even if first-order errors add perfectly at that calibration point. This is a change in the operating trajectory. It requires no further independence test.

**Intervention.** Reuse step 275's calibration texts, splits, draws and all-KV-at-three-bit control. Replay X's actual N8 .50 recurrent width history, including its initial eight-bit state, PW, correction and accumulated errors. Keep the KV background identical to the control. Recompute the 64 individual K/V three-to-two-bit prices using X's existing expression

\[
c_u=\tfrac12\max(\overline I_u,\overline{S_u^2}).
\]

Keep X's state cuts, KV cut times and number of freed bytes fixed. At each three-to-two-bit event choose the eligible unit minimizing the new \(c_u/\Delta B_u\). Preserve the original four-to-three decisions. This isolates whether the identity of the remaining expensive KV units changes.

Cross-fit on the two halves. Evaluate both orders using the opposite half's state-conditioned prices along the same schedule. Report the ratio of accumulated forecast damage, shared freed bytes and rank correlation. Also replay the two resulting schedules on held-out calibration continuations and inspect the change in logits at repeated-value accesses. A self-consistent price improvement alone cannot establish an accuracy gain.

**Kill at less than 3% held-out damage reduction**, retaining step 275's existing criterion. If it passes, require fewer new recall errors in paired free generation on fresh counters at .50 before developing the allocator further. Accuracy remains a verdict only.

The existing fast implementation costs 185 seconds per text, hence 32 texts cost about **1.64 GPU-hours** before additional recurrent replay overhead. Reuse the completed control. Smoke-test the modified path and enforce the three-GPU-hour probe budget.

**Forecast:** I expect failure. The closest measured perturbation saved 0–1.5%, and step 274's actual late-state KV selection failed to transfer between texts. Neither supplies a defensible numerical estimate for this intervention. Step 256's 80% removal of persistent damage by cleaning state, versus 1% by cleaning KV, makes the distinction worth checking once.

## Prior work and priority

[PM-KVQ §3](https://arxiv.org/pdf/2505.18610) uses first-order block sensitivity and progressive KV precision. [GGA+PW §3](https://arxiv.org/pdf/2610.39931) estimates state sensitivity on unquantized calibration trajectories. [Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/pdf/2611.38968) studies joint width choices and state error feedback. None of these establishes whether recurrent degradation changes the preferred KV head order during progressive compression.

After this probe, **measure packed peak before expanding to 9B**. Include transition workspace, simultaneous old/new allocations, PW, scales and the exact window. Derive freed bytes from actual reusable storage. A discrepancy changes the feasible allocation itself. Then test transfer on 9B with the frozen rule.

I would leave added forgetting out. The later user instruction permits it conditionally, overriding the blanket exclusion in the supplied facts. Its measured 21.2-point counter loss and increased distant recall errors fail that condition.

Requirements:
- G-31 — “weight 는 그냥 최대한 최적으로 설정한 뒤에” — Hold calibrated W4 fixed.
- G-32 — “수학적으로 state mixed precision quant 모델링” — Derive the omitted dependence through the attention differential.
- G-85 — “예측이 잘되는지를 확인을 해야지” — Cross-fit prices and verify the predicted change by replay.
- G-89 — “정답률 자체를 쓰면 벤치마크에 너무 종속적이 잖아” — No accuracy-derived prices.
- G-97 — “하드웨어 친화적이어야 됨” — Retain existing packed codecs and runtime operations.
- 12-24 02:20 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는” — Preserve the fixed-cap progressive joint schedule.
- 12-27 02:4x — “상한으로 8비트로 하자고” — Start state at eight bits.
- 12-27 03:23 — “우리 kv 탐색공간은 2 3 4” — Preserve the KV menu and four-bit start.
- 12-27 19:33 — “계속 뭔가를 묶으려고 하는데 굳이” — Individual head decisions.
- 12-28 07:49 — “더 낮출수 없으면 끝내야 하지않나” — Retain hard termination at minimum widths.
- 12-28 08:28 — “PW는 모든 state quant 에 넣는게 아니냐고” — Keep PW throughout.
- 12-28 08:54 — “독립 여부는 이미 그전 결과가 있다고” — No further independence experiment.
- 12-28 08:57 — “휴리스틱은 좀 치우고” — No fitted multiplier or hand-selected head set.
- 12-28 10:46 — “나중에 확장할 일이지 지금할일이아닌데” — No pooled memory.
- 12-28 21:48 — “토큰 로짓 등 모든 걸 고려해서” — Inspect retrieval logits and generated recall errors.
- 12-29 15:2x — “망각이 긴 출력 태스크에서 의미가 있으면 고려해도 됨” — Conditional permission acknowledged.
- 12-29 15:2x — “당연히 그에대한 trade off도 고려해야하고” — Reject the observed forgetting recipe on its recall cost.
- 12-29 17:00 — “더 나은 점수, 방법, 해결책을 찾는게 목표” — Require improvement over X itself.
- 12-29 17:0x — “GGAPW 4/6 + PMKVQ랑도 재고있지?” — Keep the fixed-state PM-KVQ comparators at mean four, five and six bits for verdicts.
- 12-29 23:41 — “토큰 단위는 지금 규려할게 아니라니까” — No token-position allocation or ceiling experiment.