I recommend replacing the closeness scores with one that keeps the sign of each error and its pile-up over time. The first test is a replay that needs no answers: it checks whether that score puts three saved write rules in the order their answers already show.

## 1. What the user wants, and what the results leave open
The user wants a method of our own: a score and a search that decide which KV head or state head is lowered next as the output grows. It must rest on a cause and a mathematical model. Accuracy may not enter the score, and neither may "the text does not end". The user wants no more room measurements, no change of the setting, and nothing decided by the lead alone (newest words, 01-02 15:38 and 15:40).

What the results establish:
- Closeness scores put plans in the wrong order. The sharpest case: rounding the state once in 9 writes has 0.39–0.60 of the KL of rounding at every write (r3857, r4999), yet it gives 7.0 [−10.5, −3.5] fewer right answers over four draws.
- Most of that pair's loss is already there at 8 bit with nothing lowered: −4.5 points, text length ×1.033 (step 429).
- The rolling write stores less error than every write, yet answers −17.4 and texts run ×1.097 longer.
- The share of writing lost does not explain the pair: once in 9 loses .118, every write .164 (step 430), so it should do better, and it does worse.
- The log-prob of ending barely moves in any pair.

What the facts leave out:
- replay70t: under every write, successive write errors are nearly independent (1.03–1.07), and the reads see 1.15–1.19.
- fx322: the errors of successive folds are not independent. The open loop matches the coherent sum in 6 of 8 heads.
- Unexplained: why a smaller error costs more answers.

## 2. The cause
KL, JSD and the gradient price all add up one squared number per token:

  C = Σ_t E‖δ_t‖²

They drop the sign of each error and every product between errors at different tokens. A head that feeds a slow decision is hurt by the error it accumulates over the L tokens that decision takes:

  D(L) = E‖Σ_{s=t}^{t+L−1} r_s‖² = L·σ²·[1 + 2 Σ_{k=1}^{L−1} (1 − k/L)·ρ_k]

Here r_s is the head's read error passed through its slice of W_o, σ² is its variance per token, and ρ_k is its correlation across k tokens. KL sees only σ².

Once in 9 holds one rounding error fixed for 9 reads, so ρ_k ≈ 1 for k < 9. The predicted ratio is D(W9)/D(W1) ≈ 9 × 0.43 / 1.17 ≈ 3.3. Decay correlation that both rules share would pull it toward 1, but the prediction stays above 1. KL predicts about 0.4.

Rival explanations, and what each predicts:
- **Lost writing (mean signed loss):** once in 9 comes out better. That is already wrong on the pair.
- **Feedback through the model's own words:** only free rollouts show the damage. But the divergence on the plan's own text also says once in 9 is better (−2.05 m nats of 5.7), so per-token measures fail even there.
- **All heads flushing on the same token:** the damage clusters at token position 0 of each 9-token cycle.

The time-coherence account fits best:
- It is the only one that gets the sign right for all three rules before measuring.
- It explains why GGA's long-horizon Eq. 8 order beats our per-token KL order: +3.75 [0.9, 6.6] points pooled over 8K and 16K.
- fx322 supports it (see section 1).

## 3. The score, and the one test
**Price of a unit** u going from width b to the next width down, b⁻:

  π_u = g_u · [D_u(b⁻, L_h) − D_u(b, L_h)] / Δbytes

- g_u = ‖W_o,u‖²_F, taken from the weights alone. A gradient-weighted g is run beside it as an ablation.
- L_h = tokens from now to the wall at the present widths, from the byte arithmetic. This makes the price a function of the token count, with no hand-set constant.
- For KV units, r is the error in the attention output of that KV head caused by its K or V codes.
- **Cost:** one replay per width, with all units at that width. This relies on the units being nearly independent, which is on record. That is 5 state widths + 3 KV widths = 8 replays of step 431's size. D then comes from prefix sums, at O(T) per head.

**First test (replay only, no answers).** Use the harness of steps 430/431: same layer inputs, 8 bit, nothing lowered. Run 24 calibration texts (not benchmark items; step 430 used judged puzzles) × 6,144 tokens.
- **Arms:** exact, every write, once in 9, rolling. Their answers are on file: 67.4 / 66.0 / 62.9 / 50.0.
- **Readouts:** D(L) at L = 1, 9, 64, 512, 4096, summed over the 768 heads with g; the same D built from the codec's own rounding residuals with no exact reference (D_res); KL split by token position in the 9-token cycle.
- **Primary reading:** L = 4,096, frozen before the run. It is close to the ~4,600 tokens a cut is held at 8K .50.
- **Kill:** D(W9)/D(W1) ≤ 1.0 at L = 4,096, with the upper end of the bootstrap over texts below 1.1. Rolling must also come out worst.

**What follows each outcome:**
- **It passes:**
  1. One causal test in answers. Arm "every write, held": every write's own error held for 9 reads, so σ² and KL stay at every write's level. The cause predicts at least 3 points below every write; KL predicts level. A result within ±1.5 with −3 excluded refutes the cause.
  2. Saved falling-width pairs as controls. GGA's order must get the lower D, and the rightly ordered pairs must stay right: KV price ×4 (+4.5) and permuted KV heads (+3.8).
  3. A queue priced by D against Og (our queue with GGA+PW's state-head order) at 8K .60.
- **It fails:** same-prefix rollouts, to test feedback through the model's own words.
- **Only the cycle-position effect shows:** stagger the flush token per head, at equal bytes.

**M and U.**
- **M:** 3 points.
- **Reordering cuts on Qwen at .50:** U is about 0.75 [0.12, 1.50] (step 427), and state widths cost no answers (step 432). U < M, so this lever ends on Qwen at .50. The problem stays open.
- **Qwen .60, Falcon-H1R and Nemotron puzzles:** U is unknown. The only bounds on file are the upper ends of 6 and 8.8 on the Falcon and Nemotron puzzles. The cheapest measurement is step 3 above.
- **Contribution 2 (the state code):** the score would have rejected once in 9 and rolling with a ~1 GPU-h replay, before any answers run.

## 4. What is not to be done now
- Do not extend steps 434/435 or report them as progress.
- No widths below 2 bit, no length or agreement scores, no ceiling runs, and no new rounding variants until D has screened them.

The owed list:
- **Before the answers step:** owed 93 (the plain published rival).
- **Lost their reason:** 104 (the Falcon files screen), 35 and 44 (codes judged by KL), and 97, because the KL family already orders this pair wrongly.
- **Behind the test:** 25, 49, 58 and 83.

Earlier decisions that were wrong:
- **01-02 07:47:** declined loop gain as "distance to the uncompressed path". That mixed up having a reference with the form of the measure.
- **01-02 02:22:** screened D (reverse KL on the plan's own text) and J. Both add one term per token, so they could not test this cause.
- **01-02 15:12:** started step 434, a room measurement. The user called it a detour.

## 5. The particular question, and published work
- **2609.30950** (opened): its Prop. 1 assumes noise "uncorrelated across … write-backs". Its own simulations find lag-one correlations up to 0.23, and its model overstates gains by 1.7–2.6×. It lists "correlated rounding" as needing further study and reports NLL only.
- **2611.01864, Prop. 3:** rounding-to-nearest errors at different steps reinforce each other. It uses a teacher-forced loss and does not allocate.
- **2612.50297:** a diagonal Fisher score fails when errors add with sign, but over weights, not time.
- **PACE Eq. 5:** assumes independent errors, so it predicts that longer periods help. Our pair shows the opposite.
- **LeapQuant:** once per window beats per-step INT8 (7.1 → 82.4), but without a write queue. That is a different condition from ours.

The strongest method on file is GGA+PW's Eq. 8 order. It is already in our comparison as Og, and D must beat Og, not X.

A question only the user can answer: does a score that compares each head with the exact state on calibration text (not a divergence of output distributions) count as "not closeness", or must it be the no-reference residual form?

Sources: [2609.30950](https://arxiv.org/html/2609.30950), [2611.01864](https://arxiv.org/pdf/2611.01864), [2609.38166](https://arxiv.org/pdf/2609.38166), [2609.38169](https://arxiv.org/pdf/2609.38169), [2610.15139](https://arxiv.org/pdf/2610.15139), [2611.38968](https://arxiv.org/pdf/2611.38968), [2610.39931](https://arxiv.org/pdf/2610.39931), [NeurIPS listing of 2610.15139](https://neurips.cc/virtual/2026/173810), [hyper.ai listing of 2609.38169](https://hyper.ai/ko/papers/2609.38169), [deeplearn.org listing of 2609.38169](https://deeplearn.org/arxiv/834630/stepquant:-when-and-where-errors-matter-in-delta-rule-recurrent-state-quantization), [2606.18114 (sigma-delta ruled out for SSMs)](https://arxiv.org/pdf/2606.18114), [2311.14114](https://arxiv.org/html/2311.14114v4), [2602.22136](https://arxiv.org/html/2602.22136v2), [2112.09183](https://www.arxiv.org/pdf/2112.09183), [2207.10083](https://arxiv.org/pdf/2207.10083v1.pdf), [2508.15008](https://arxiv.org/pdf/2508.15008), [1611.02024](https://arxiv.org/pdf/1611.02024v2.pdf), [2301.13330](https://arxiv.org/pdf/2301.13330), [US patent 11722146](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11722146)

Requirements:
- 2027-01-02 15:40 "근본적인 원인이나 해결책을 찾는 방향이 아니잖아": the first step tests a cause, not room.
- 2027-01-02 04:0x "KL 기반이면 결국 gradient 로 근사하는 방향아닌가? 아예 다른 방향은 잘 안되나?": D keeps the sign and the cross-time terms that KL, JSD and the gradient drop; D_res needs no reference.
- 2027-01-02 15:38 "관련 연구는 찾아봤나?": the nearest papers are opened and cited, with what each lacks.
- 2026-12-26 02:41 "gradient 를 쓰지 않는다면 어떤게 문제라서": the gradient's failure is named as a per-token sum of squares.
- 2026-12-26 02:57 "출력이 늴어날수록 KV와 state를 동적으로": L_h makes the price a function of the token count.
- 2026-12-26 02:44 "출력을 끝내지 못한다 자체로 어떤 score … 휴리스틱": no length or ending term in D.
- 2026-12-28 21:44 "정답률을 직접 사용하는방법이잖아": no labels; the answers on file only judge.
- 2027-01-02 02:10 "방법적인 개선으로 해야지 왜 확장하는 형태로": widths, caps and tasks stay as set.
- 2026-12-27 19:33 "계속 뭔가를 묶으려고": one state head, one KV head's K or V.
- 2026-12-29 23:41 "토큰 단위는 지금 규려할게 아니라니까": no token positions, no ceiling test.
- 2027-01-02 02:13 "너혼자 하니까 계속 이상한데 빠지는 거잖아": the test goes to Codex and Claude before anything is built.
- 2027-01-02 07:37 "로그인 노드 메모리 다써서": replay readouts run as a CPU job.
