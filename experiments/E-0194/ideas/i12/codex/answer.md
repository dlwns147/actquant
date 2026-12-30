## My diagnosis

**The strongest remaining explanation is repeated damage to stored state after a cut.** X chooses which head to lower reasonably well, but accepts the existing rule for writing that head indefinitely. These are different decisions.

Three observations matter.

- Searching 81 alternative orders failed to save 3% in gradual KL. Even making slow heads’ 3→2 transition five times more expensive saved only 1.1% in actual replay (step 298b).
- Periodic rounding reduced read error to 65–69% of the original at 3 bits, 39% at 4 bits and 22–24% in fast 2-bit heads. Slow 2-bit heads barely benefited.
- At .50, gradual X scores 63.3% on counter lines against 7.1% with its own final widths from the beginning. Exposure to low precision matters enormously. The remaining gap to the uncut model is 7.3 points.

The first result weakens the search explanation. The second suggests **two failure mechanisms**. Repeated rounding damages otherwise usable representations, while some slow heads lose information even with infrequent rounding. Their scale ratio of .27 is evidence of collapse, but forcing the unrounded scale actually worsened their reads. Its cause remains open.

The 143/400 memory stops are a separate physical limit. Changing writes cannot move that limit. Neither can the counter results establish how much of the maths deficit comes from damaged reasoning.

## The decision I would reverse

I would reopen Q9 as a causal intervention. Its static accuracy result justified withholding adoption. It did not justify abandoning the mechanism. Two independent forced-text comparisons showed 58% and 47% less KL at identical storage, with 49% less state kernel time. The accuracy experiment could not distinguish improved content from changed completion behavior.

## One test first

Run **one paired four-arm experiment** on the existing 100 counter texts, Qwen3.5-4B W4, 4K setting, .50 cap, on gs14. Freeze X’s actual cut schedule, KV operations, sampler and seeds. Keep the eight FP8 slots throughout.

| Arm | State write |
|---|---|
| A | Deployed X, including correction |
| B | X without correction |
| C | Q9 without correction |
| D | Q9 with correction refitted for its own folds |

For Q9, retain pending writes separately, include them in every read, and fold the eight pending writes plus the arriving ninth into the base with one rounding. At a width change, re-encode the base at the required width and preserve pending writes. Never allocate a second persistent state. Fit D by the existing least-squares procedure on calibration traces of whole folds. Nine follows from the available eight slots.

Use B–C to isolate rounding frequency and A–D to judge the deployable change. Record correct lines, new recall errors on matched accesses, digit logits, read errors by head and width, measured peak bytes and tokens/s. Report the existing GGA+PW 4/5/6 plus PM-KVQ controls alongside. Estimated cost is about two GPU-hours after implementation.

**Kill criterion:** I propose two percentage points of correct lines as the smallest worthwhile gain over A, matching the observed early-queue alternative and recovering 27% of the 7.3-point deficit. Kill D if the paired 95% upper bound is below +2. Advance if the lower bound reaches +2 and recall improves. Otherwise leave it unresolved. If C improves reads substantially without improving recall over B, reject repeated rounding as the principal explanation of lost content.

## What follows if it works

For fixed inputs, write the recurrence as \(S_t=A_tS_{t-1}+E_t\). A rounding residual \(r_j\) contributes to a later read through

\[
q_t^\top A_t\cdots A_{j+1}r_j.
\]

Buffering removes intermediate residuals. It also changes the residual at the fold. Measure both effects by replaying each candidate transition from its actual incoming state on calibration traces.

For each head and candidate width, choose between sliding PW and Q9 by the smaller mean squared read deviation from the uncut trajectory over the remaining feasible generation horizon. Recompute X’s gradient price using that selected write trajectory, then compare state and KV cuts per freed byte as before. Test against uniform Q9. If uniform Q9 wins equally, discard the selector.

The potentially distinct contribution is choosing the write rule **at a precision transition**, conditional on inherited state and remaining exposure as KV consumes memory. Repeated rounding itself occurs at static widths too. [PACE](https://arxiv.org/pdf/2610.29545) already combines periodic encoding and retention-sensitive precision. [LeapQuant](https://arxiv.org/pdf/2609.38166) buffers updates. [GGA+PW](https://arxiv.org/pdf/2610.39931) supplies the gradient and sliding-window baseline. [Joint quantization](https://arxiv.org/pdf/2611.38968) uses full-precision residual feedback. None establishes this transition-dependent choice under progressive joint cuts.

**Forecast.** I expect C/B read-error ratios near .65–.69 at 3 bits and near 1 on slow 2-bit heads, from step 242. Counter accuracy gain is unknown. The static Q9 result of −1.7 [−4.1, +.6] gives no basis for forecasting a positive maths gain.

Do not start another price search, move to 9B, introduce pruning, or optimize stopping. The later user instruction permits forgetting conditionally, overriding the blanket exclusion in the facts. Evidence of general long-output benefit is still missing.

Requirements:

- 12-24 02:20 “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve gradual joint cuts under one cap.
- G-97 “같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨” — Reuse eight slots and measure throughput.
- 12-28 21:44 “정답률을 직접 사용하는방법이잖아” — Calibration uses reads and gradients. Accuracy judges the locked method.
- 12-28 21:48 “그니까 정답률에 대한 근본적인 분석을 반영해서 해결책을 제안해야지 accuracy 만 보는게 아니라 토큰 로짓 등 모든 걸 고려해서” — Measure recall, digit logits and propagated errors.
- 12-29 15:2x “망각이 긴 출력 태스크에서 의미가 있으면 고려해도 됨” — Conditional permission acknowledged. No added forgetting yet.
- 12-29 17:00 “기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을 찾는게 목표인건 알지” — Require improvement over deployed X.
- 12-29 17:0x “GGAPW 4/6 + PMKVQ랑도 재고있지?” — Retain the requested controls.
- 12-29 23:41 “토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까” — Decisions remain per head.
- 12-30 05:43 “그냥 pruning으로 느껴지는데 이게 지금 우리 점수 탐색 해결책 등 중요한 부분의 기여인가?” — Leave pruning aside.
- 12-30 05:47 “이전 score 관련 실험들과 관련 연구들을 참고해서 근본적인 gap, solution 에 대한 프로세스 밟아봐” — Compare the causal explanation against failed searches and published buffering.
- 12-30 13:44 “그리고왜 9b로 갑자기 넘어가는 거지 근본적인 해결책이나 원인을 안찾거?” — Stay on 4B.
- 12-30 13:47 “지금 중요한 판단을 너혼자 하나 시작 계획 판단 등 중요한 거를 왜 다른 모델들이랑 같이 안하지?” — Submit this independent recommendation for collective decision before execution.