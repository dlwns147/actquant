## Recommendation

Run one controlled replay that separates **accumulated matrix rounding, scale feedback and sensitivity to a single rounding**. Keep the existing allocation score until that test establishes which error it should price differently.

### What the evidence establishes

The goal is better long-output accuracy under a fixed measured memory limit, using a general rule for lowering state and KV precision together. The user wants a better decision rule or quantizer, with an explanation that survives changes of architecture and task. Beating methods that leave memory unused is insufficient.

Falcon-H1R-7B gives the strongest evidence for repeated matrix rounding. Exact waiting writes retain 99.4% of the KL, whereas an exact matrix with FP8 waiting writes produces 3.4% (r4440). Another result matters here. Rounding every ninth write instead of every write reduces 8-bit KL to .142 of its former value, versus .667 at four bits (r4203). The frequency of rounding matters enormously even at eight bits.

The apparent insensitivity to width remains unproven. A gradual queue changes selected heads late. Comparing it with an uncut eight-bit state confounds width, exposure and head selection.

Qwen's roughly equal starting and cutting losses are provisional. Step 344 missed its preset 1.9-point starting-loss threshold. Step 353 cleared only the prompt KV question. Wait for step 355 before interpreting the state contribution. Falcon's counters also reverse the aggregate picture, with starting codes accounting for just .076 of KL (r4398).

### Most likely cause

For fold \(j\), write the state error as

\[
e_j=A_j e_{j-1}+\epsilon_j,
\qquad
\epsilon_j=Q_b(S_j+A_je_{j-1})-(S_j+A_je_{j-1}).
\]

Here \(S_j\) is the exact state and \(A_j\) propagates previous error through nine writes on fixed inputs. Slowly forgotten errors survive into later folds. Rounding on a grid derived from the already rounded state can reinforce them.

I favor accumulation. Scale feedback is plausible, but r3430 established its importance in only a few Qwen heads. Increasing sensitivity to late reads would instead make even freshly rounded exact matrices increasingly harmful.

### One deciding test

Extend `code/hy348.py`. Replay step 345's eight Falcon texts, identical token IDs, exact prompt read, exact KV, FP32 recurrence and exact waiting writes except in the deployment controls. Keep the original nine-write period.

| Arm | Matrix treatment |
|---|---|
| E | Exact throughout |
| B | Existing eight-bit codec |
| R | At every fold store \(Q_8(S_j)\) from E |
| Y | Round B's own evolving state using both scales computed from E |
| C | Eight bits, retain the initial column maximum scale without least-squares refitting |
| W | Ordinary signed 12- and 16-bit integer codecs |
| D | Existing FP8 queue, then separately exact ninth write with BF16 B vector |

Apply each matrix rule at prompt storage too. Implement genuine integer widths with \(q_{\max}=2^{b-1}-1\). The existing codec bypasses 16 bits and `SW` excludes 12. Existing `rs=1` restores an exact matrix after coding, so it cannot substitute for R.

Measure paired total KL ratios to B, first and last 1,000-token ratios, state error norms and clipping counts. Report natural texts and counters separately. Bootstrap whole texts with paired 95% intervals.

Use the existing 10% decision threshold. A ratio ≤.90 with upper endpoint below one passes. A lower endpoint above .90 kills that intervention as a 10% lever. Otherwise repeat once on fresh texts and park unresolved outcomes.

- **R succeeds, Y and C fail.** Accumulation dominates. Test transition-specific quantization. At each width drop, choose between the existing refitted grid and the old grid rescaled by \(q_{\max,\mathrm{old}}/q_{\max,\mathrm{new}}\), minimizing accumulated squared projected read error on calibration replay. Carry the winning grid into the next fold. Compare against the best uniform grid rule.
- **Y or C succeeds.** Scale movement or clipping matters. Adopt a successful deployable C as baseline. For Y alone, test scales propagated from the previous decoded matrix through the actual decay before incorporating pending writes. Require improvement over C.
- **R fails and wider codes help.** Price sensitivity from the already lowered prefix. Fork disputed cuts at identical bytes, measure incremental KL per freed byte and compare ordering with SP (owed 25).
- **W also fails.** Audit numerical floors and read-path sensitivity before proposing another codec.

**M** is 10% lower real-queue KL for screening and three accuracy points for advancement, following existing decisions. **U is unknown.** Exact replacement measures removable damage in this replay. It cannot bound answer gains or nonlinear interactions. Measure the same replacement inside the gradual queue before building a repair.

### What waits

The earlier inference that accurate isolated prices exhaust head allocation was premature. r4386 covers exact prefixes only. Keep SP, whose corrected Falcon ratio against GGA is .709, and abandon the withdrawn saturation explanation.

Complete owed 35–36 here. Owed 34 precedes generalization. Matched writes, physical peak, throughput, fresh content tests and coupled answer forks precede claims. Keep owed 39 and 41 independent. FP32 attention scores address lost precision around huge common key offsets, but the user's packed-cache replay remains necessary before removing centering.

[PACE](https://arxiv.org/abs/2610.29545) already buffers writes. [Scale-state feedback](https://arxiv.org/abs/2610.15139) already tests reference scales. Neither establishes a transition rule for falling widths competing with KV. [GGA+PW](https://arxiv.org/abs/2610.39931) with [PM-KVQ](https://arxiv.org/abs/2505.18610) is already compared. Its matched-write version and the corrected joint-grid baseline remain owed. No novelty claim yet.

Requirements:

- 2026-12-19 — "같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨" — Keep deployed storage unchanged and measure operations and throughput.
- 2026-12-24 — "정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥" — Preserve the joint fixed-cap allocation.
- 2026-12-28 — "dynamic state mixed precision 만의 보정식이 기여점이 될건데 휴리스틱 베재하고 논의해서 프로세스 밟아봐 기존 연구도 참고하고" — Derive the transition decision from propagated error and test published controls.
- 2026-12-29 — "토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까" — Retain head-level decisions.
- 2026-12-30 — "일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행" — Give separate, falsifiable routes to a quantizer and score.
- 2026-12-31 — "다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임" — Require matched replication across recurrent families.
- 2026-12-31 — "왜 계속 원본이랑 다르게 구현된게 많지? 그냥 처음부터 다시 확인해봐 다른것도 뭐가 있는지" — Retain the original-implementation audit and corrected comparisons.
- 2026-12-31 — "그니까 왜 K 평균 빼기를 해야하는 근본적인 원인과 그에 대한 해결책을 제안해야지" — Verify score precision and centering separately in the original packed cache.