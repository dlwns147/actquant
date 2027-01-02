## Recommendation

Keep W1 as the working state code. First determine whether R1 lengthens reasoning because it changes **when the matrix forgets old information**, or because W1 repeatedly rounds the waiting updates. The existing comparison changes both.

The user wants a better allocation method and a better state quantizer within the existing memory budget. Step 420 establishes a real advantage over PM-KVQ with a five-bit state, +5.53 points at matched peak memory across three tasks. Much of that advantage comes from accommodating more tokens. It does not establish a better score or quantizer.

### Why smaller error can produce longer reasoning

There is an important distinction in the actual code.

Write the recurrence as \(S_t=A_tS_{t-1}+B_t\), where \(A_t=a_t(I-\beta_t k_tk_t^\top)\) and \(B_t=\beta_t k_tv_t^\top\).

- W1 applies today's \(A_t\) to the matrix and waiting writes immediately, repeatedly rounding their left vectors.
- R1 (`code/kern405.py`) applies the **eight-token-old** transition to the stored matrix. It reconstructs the current read by replaying the pending transitions.
- The supposedly equivalent A/1 replay in `code/hy417.py` applies today's transition immediately and leaves the transformed left vectors unrounded. It also initially codes \(\beta k\) in FP8, whereas R1 stores the raw key in BF16.

These are algebraically related before rounding. After rounding, \(Q(AS+B)\ne AQ(S)+B\). The reported error measurements therefore need an implementation-matched check.

My leading explanation is that repeated nearest rounding of the matrix suppresses small decay and erase operations in persistent heads. R1 preserves recent information accurately while retaining obsolete information too long. W9 allows nine updates to accumulate before rounding. W1's separate treatment of the updates may partially offset the matrix error.

This explains the ordering of length ratios, R1 1.097, W9 1.033, W1 1.014, better than total read error does. It remains a hypothesis. Step 417's small average shrinkage does not exclude concentrated retention errors. E-0186 measured coherent error accumulation of 5.49 times the independent-error prediction at eight bits.

The strongest rival is that repeated FP8 rounding of waiting vectors itself changes reasoning. Another is that tiny changes to generated words lead to different reasoning paths without systematic retention bias. The shared-prefix closing-token shifts actually oppose a simple direct suppression explanation. R1 raises its log probability by .023 nats. Step 73 also found that fixed-text closing probabilities could predict the wrong direction.

### One test first

Run a **matched transition experiment** on the saved step-429 inputs before another full generation table. Use the first draw of all 109 puzzles, where the length effect is largest. Replay exact-state trajectories through the following four state implementations, with the same recorded layer inputs, eight slots, eight-bit matrix, nearest rounding and zero correction.

1. W1 unchanged.
2. W1 with FP8 initial left vectors but subsequent transformations in FP32, as A/1.
3. The second arm with the initial left vector computed from R1's stored key and beta.
4. Actual R1.

FP32 is diagnostic scratch only. Verify each production arm against its kernel before interpreting results.

For each head and step compute the matrix rounding residual \(e=Q(X)-X\), and the intended removal \(d=(I-A)M\), using the transition actually folded. Measure

\[
r=\frac{\sum\langle e,d\rangle}{\sum\|d\|^2}.
\]

Positive \(r\) means rounding restores removed content. Also measure the signed loss of incoming writes by projecting onto \(B\), jointly regressing on \(d,B\) to separate correlated components. Report by head, using the slowest tenth by calibration decay as the published primary subgroup.

I predict the largest excess retention in arm 4 versus 3. The waiting-vector explanation predicts the largest change between 1 and 2. Compare each difference with half the total 4-minus-1 difference, the threshold for explaining a majority. Bootstrap items together, 20,000 times as in step 429. Reject the matrix explanation if its upper 95% bound falls below half, or if R1 shows no excess retention. If ambiguous, extend once to the remaining draws. If neither mechanism separates, park both and investigate feedback through generated words.

### What follows

If matrix retention wins, test carrying the scalar decay in the existing matrix scale between folds, applying the accumulated factor exactly once when changing width. Quantize only the remaining erase and write update in that coordinate system. Compare against ordinary W1, W9 and published stochastic rounding. If waiting-vector rounding wins, retain W1 and investigate its signed effect before removing it.

**M = 3 accuracy points**, the existing decision threshold. **U is unknown.** Step 429's 17.38-point R1 deficit is no ceiling over W1. The smallest subsequent gain test must compare the resulting repair against W1 at .50, 8K, identical batches and cuts, followed by KOR and another hybrid before adoption.

Do not extend W9 merely to classify its length. Its falling-width loss already repeated. Step 429's attribution to waiting writes was premature. Step 427 closes only four saved orders for finished-answer selection, with an upper bound of 1.50 points. Agreement remains parked. Owed 25, 93 and 97 precede their respective score claims, none precedes this diagnosis. Owed 35's waiting-format branch lost its reason on Falcon.

[Cannot Forget, Cannot Stop](https://arxiv.org/abs/2612.29580) already establishes stalled decay and a scale remedy. [Lost in Rounding](https://arxiv.org/abs/2611.12127) establishes longer reasoning. [GGA+PW](https://arxiv.org/abs/2610.39931) supplies the strongest working state allocation here. The open contribution is preserving the correct transition across delayed writes **and changing widths**. A scale remedy alone is already published.

Requirements:

- 2026-12-24 — "정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥" — Keep the fixed memory cap and dynamic reductions.
- 2026-12-30 — "일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행" — Require a methodological improvement over the working system.
- 2026-12-31 — "다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임" — Require cross-architecture validation.
- 2027-01-01 — "GGA+PW + KV 고정 배분 는 재지 마셈" — No new fixed-split arm.
- 2027-01-02 — "ㄴㄴ v 내리는 거 하지마셈 급한거도 아닌데 그니까 성능 개선의 여지를 뭔가 방법적인 개선으로 해야지 왜 확장하는 형태로 하려는 거지." — Leave the precision menu unchanged.
- 2027-01-02 — "KL 말고 다른 방향으로 가능한지 다른 모델들과 논의해서 프로세스 밟아봐" — Test signed retention and write loss independently of output-distribution distance.