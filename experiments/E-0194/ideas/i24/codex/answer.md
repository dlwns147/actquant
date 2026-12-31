## Run a controlled answer experiment before changing either price

The next question is whether choosing different state cuts, **starting from exactly the same generated history**, changes the probability of solving a problem. The present experiment cannot isolate that effect. More seeds under the existing execution scheme would estimate average performance, but would leave its mechanism difficult to establish.

### What the evidence says

The user wants an efficient, theoretically justified way to decide which state and KV precision to sacrifice as memory fills, with a state quantizer suited to those changes. Better memory utilization alone is insufficient.

The stored-path score has made genuine progress. On Falcon-H1R, its single-head ranks of .996 and .995 approach measurement repeatability. With the same allocation procedure, its head choices reduce KL by 9.6% or 18.2%, depending on the width counts. The counts themselves also matter. The extreme two-bit prices remain inaccurate.

Three observations qualify that success.

- In `code/readan328x_all.txt`, 92 of 109 uncompressed puzzle answers reach the first differing cut. Insufficient exposure alone is an unlikely explanation. Yet **all 109 pairs diverge before that cut**.
- G2 wins 19 puzzles that P4 loses, 17 within P4's reach. SP also wins 19, 17 within reach. Extra length directly accounts for at most 2/109 = 1.83 points of either arm's exclusive wins on these samples. The difference between their net gains comes from losses.
- Qwen's counter tie in answers coincides with a KL ratio of 1.001 (r4351). Tiny-R's ratio is 1.100 (r4276). Neither establishes that reducing KL fails to improve answers where the reduction actually occurs.

The strongest explanation for the present uncertainty is uncontrolled divergence under sampling. A competing explanation is that the score protects predictable continuations while leaving consequential reasoning choices unprotected. A third is that almost any competent joint allocation suffices. These predict different outcomes once the histories are coupled.

### The first test

Finish step 335 and read its uncompressed disagreement and power estimates first (owed 32). Keep step 333 running. Neither requires another method.

On Falcon-H1R, use the existing 109 puzzles, .50 cap, 16,384 tokens, temperature .6 and all other step-328 settings. Freeze corrected plans. Run four arms, SP, G2, an identical G2 duplicate and P4. Approximately 2.4 GPU-hours at the recorded rate.

1. Compare actual initial widths by head identity and ordered cut events. Generate SP and G2 once until immediately before their first different operation. Clone KV, recurrent state, pending writes, positions and sampler state. Continue each policy naturally. P4 starts independently from its own prescribed initial state.
2. Use identical fixed batch shapes, padding finished rows, and random draws indexed by item, seed and decoding position. Execute the duplicate through the separate branch machinery. **Any duplicate token disagreement invalidates the experiment.**
3. Score every item, including identical early endings and unfinished failures. Record first differing token, correctness, and correctness with each queue retrospectively cut at P4's individual reach. Report paired item-bootstrap 95% intervals. Keep calibration overlaps separate. These previously examined items provide diagnosis only.

**M = 3 accuracy points**, the existing step-323/328 decision threshold. For SP over G2, the sample ceiling from `readan328x_all.txt` is (109 − 84)/109 = 22.94 points, even granting every G2 failure recoverable. The population ceiling is unknown. The coupled experiment measures exposure and recoverable failures directly.

- SP gains at least three points with interval above zero → confirm on fresh items, then separate head choice from width counts using step 334's crossed arms.
- Upper endpoint below three → retire this score substitution for these conditions. If both queues beat P4, test whether dynamic state reduction itself explains the gain.
- Otherwise use step 335's power calculation for one stronger paired test, then park an unresolved result. A repeatable G2 advantage warrants examining the first changed reasoning decisions before designing another score.

### What waits

The earlier decision to use uncompressed minus P4 as a ceiling on allocation gains was mistaken. Compression can change the sampled solution in either direction. Step 335 measures variability, not a mathematical ceiling.

Defer exhaustive KV pricing. Qwen's .663 KV damage share (r4095) measures damage, not removable allocation error. A sixteenfold price range already produced little answer movement (r3973). If the state substitution fails, measure disputed KV cuts from identical already-lowered prefixes before building a new price (owed 19, 25, 28).

Owed 30 requires the coupling above. Physical peak accounting (2, 12, 13) precedes any equal-memory claim. Fill competitors, slot periods and new counter calibration (1, 5, 8) concern different interventions. Nemotron KOR (26) cannot resolve this comparison.

### Published comparison

[PM-KVQ](https://arxiv.org/abs/2505.18610) progressively shrinks KV. [GGA+PW](https://arxiv.org/abs/2610.39931) addresses recurrent writeback. Their strongest observed combination, P4, is included. The [joint hybrid study](https://arxiv.org/abs/2611.38968) uses uniform allocations. [FisherQuant](https://arxiv.org/abs/2612.33476) studies trajectory-sensitive weights. None establishes this dynamic head-choice effect. [Published inference reproducibility results](https://arxiv.org/abs/2506.09501) support the duplicate control. Owed 22 remains before claiming novelty.

Requirements:

- 2026-12-24 02:20 — “정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥” — Retain the fixed cap and real progressive cuts.
- 2026-12-28 15:50 — “우리만의 기여가 될수 있는 근본적인 원인이나 해결책을 찾도록 프로세스 계속 밟아” — Isolate the allocation decision from additional reach.
- 2026-12-28 21:48 — “그니까 정답률에 대한 근본적인 분석을 반영해서 해결책을 제안해야지 accuracy 만 보는게 아니라 토큰 로짓 등 모든 걸 고려해서” — Trace divergence and reasoning decisions without fitting accuracy labels.
- 2026-12-29 23:41 — “토큰위치별 상한이 뭔데 토큰 단위는 지금 규려할게 아니라니까” — Preserve head-level allocation.
- 2026-12-30 20:29 — “일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행” — Test the score independently of the quantizer and the memory advantage.
- 2026-12-31 02:27 — “다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임” — Retain Falcon, Nemotron and Qwen evidence and restrict conclusions to demonstrated conditions.