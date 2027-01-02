## Recommendation

Keep W1 as the default. Test whether heads that **read recently written information before it reaches the quantized matrix** need W1, while heads that mostly read older information benefit from W9. The 98 heads in step 443 are candidates for protection. Their membership alone is insufficient grounds for a method.

### What the results establish

The goal is better long-output accuracy at fixed peak memory as both memories shrink, with an efficient allocation method and a state quantizer that contribute independently.

Step 443 found a real lead worth pursuing. Giving W9 to the 98 structure heads instead of their matched controls costs 3.87 points, including 3.68 on lines both arms wrote. But giving those heads W9 instead of giving everyone W1 costs only 0.92 [−3.11, 1.19]. The controls may benefit disproportionately. Nobody has established that the 98 require protection.

There is another confound. Their median first width cut comes 4,608 tokens later than the controls'. Matching half-life and layer left precision exposure unmatched.

The broader evidence matters too. W9 gains 3.71 counter points at .60, mostly by sustaining the requested sequence longer (r5204), yet loses 7.0 points on 8K maths and puzzles at .50 over four draws (r5424). Its substantially smaller accumulated read error (r5462) predicts the wrong answer ordering. Decay alone also failed against random assignment.

Contribution 1 remains open. The four-order oracle in r5166 gained only 0.75 points on finished answers. That bounds those choices. Label-free answer agreement gained 7.1 points in r5372, mostly through completion, and lost its demonstrated advantage at a common deadline in r5392. Neither result exhausts scores outside KL.

### Cause and proposed rule

W1 keeps the latest eight writes separate. W9 periodically folds them into the matrix, exposing recent information to rounding sooner while reducing repeated rounding of older information. Which effect matters depends on **when a head uses its writes**. This explains why equal decay need not imply equal sensitivity. It remains a hypothesis.

On the existing ungraded calibration trajectories, decompose the exact recurrence into individual propagated writes. For write \(B_i\), transition \(A_j\), and query \(q_t\), calculate

\[
e_{it}=\|q_t^\top A_t\cdots A_{i+1}B_i\|_2^2 .
\]

For each head calculate the fraction of total write-read energy belonging to writes still separate under W1 but already folded under W9. Use the actual queue membership at readout, including flush phase. Accumulate numerator and denominator over calibration tokens before dividing. Eight and nine come directly from the existing codec. No answer labels, gradients or fitted threshold enter.

High fractions predict a W1 advantage. The rival explanation, fewer matrix roundings alone, predicts W9 throughout. Precision exposure predicts no difference after matching the width histories.

### One deciding experiment

Freeze the score before reading fresh answers. On Qwen counters .60, pair heads within layers by minimum total absolute difference in their scheduled bit widths summed over decode positions, breaking ties by head index. Within each pair give W1 to the higher fraction and W9 to the other. This deliberately balanced assignment tests the mechanism without fitting a cutoff.

Run the following arms with identical cuts, measured peak bytes, slots and two fresh paired draws over the same 100 texts.

- Proposed assignment and its reverse.
- Random assignment within pairs, using the first evaluation seed.
- W1 on the slower head within each pair.
- Uniform W1 and uniform W9.

Complete owed 83 first because this exceeds four counter arms. Owed 108 is included. At the recorded rate this costs approximately 4.8 GPU-hours.

**M = 1.9 percentage points**, the existing counter decision threshold. **U is unknown.** No saved arm measures these assignments, and the 3.87-point contrast cannot bound their gain. This is the smallest direct test of the proposed rule with both published endpoints and required controls.

Require a gain of at least 1.9 over the better uniform rule, positive paired simultaneous 95% lower bounds against every comparator, and positive improvement on commonly written lines. Bootstrap whole texts with their draws together.

If it passes, require the existing three-point noninferiority margin against W1 on 8K .50 maths and puzzles, then test another hybrid. If the reverse wins, reject the proposed mechanism. If a simple control wins, retain that baseline and retire this selector. If intervals straddle the decision threshold, double the draws once, then park unresolved results.

### What to stop

The mistaken decision was assuming sensitivity to low widths implied benefit from W9. Step 443 refuted that direction. Reversing the 98-head lookup after seeing answers would compound the mistake.

Do not revisit added forgetting, lower V, or build FP32 feedback now. Step 432 found no demonstrated answer loss from falling state widths alone. Owed 25, 93 and 97 remain relevant to separate allocation and KL claims. The remaining architecture, KV timing and reporting obligations do not precede this test.

[PACE](https://arxiv.org/html/2610.29545) derives periodic rounding benefits from decay. [GGA+PW](https://arxiv.org/html/2610.39931) protects recent writes with a sliding window. [LeapQuant](https://arxiv.org/abs/2609.38166) also buffers updates between quantizations. None of these establishes selection by the timing of actual reads under falling widths. Both competing write schedules are represented here. The strongest existing joint allocation remains fixed across arms so its advantage cannot be mistaken for a new state-code contribution.

Requirements:

- 2026-12-24 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Preserve dynamic joint cuts and equal peak memory.
- 2026-12-28 — “dynamic state mixed precision 만의 보정식이 기여점이 될건데 휴리스틱 베재하고 논의해서 프로세스 밟아봐 기존 연구도 참고하고” — Derive the selector from the recurrence and queue semantics.
- 2026-12-28 — “정답률을 직접 사용하는방법이잖아” — Use ungraded calibration only.
- 2026-12-30 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Isolate contribution 2 and preserve the open question for contribution 1.
- 2026-12-31 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Require cross-architecture confirmation.
- 2027-01-02 — “ㄴㄴ v 내리는 거 하지마셈 급한거도 아닌데 그니까 성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지.” — Leave the precision menu unchanged.
- 2027-01-02 — “그니까 우리 목표 기여 부분에 대해서 계속 관련 연구 찾아서 근본적인 gap, hypothesis, solution, method 찾는게 유일한 진행상황임 계속 프로세스 밟아” — Test a causal prediction against competing explanations and published remedies.
- 2027-01-02 — “왜 기여 1이 여지가 없는 거지 점수 부분은 gradient 나 kl 기반이 끝인가?” — Limit the negative conclusion to the tested menu and propose a distinct read-timing signal.