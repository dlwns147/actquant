*The workspace is read-only and the write approval request failed, so `answer.md` remains empty. My independent recommendation follows.*

## 1. Decision

**Give state one controlled allocation test now. Start the joint memory ledger in parallel.** Defer a large joint search until we know which reproducible state plan to price.

E-0190 identifies a rounding effect at one accuracy-informed width map. RSR gains 5.84 points [3.47, 8.20] on HX1017, almost exactly the 5.99-point fall in cap hits. The remaining gap to exact decode is 2.84 points [0.8, 4.9], just 18 net answers.

The important unknown is how much of 89.6 survives removing HX’s layer choices, especially below 7 MB. Comparing with DB7’s 67.5 changes widths, dither and rounding together. Earlier matched evidence (E-0169) favored HX by 14.1 MATH and 9.8 Zebra points over DB7. RSR could erase that dependence.

## 2. Next experiments

**Experiment A — Complete the factorial.**

| Width plan | Quad | Quad + RSR |
|---|---:|---:|
| HX1017 | 83.8 | 89.6 |
| DB7 | Run | Run |

Two new arms, **5.4 GPU-h**. Freeze E-0190’s table, rank 8, λ=32, K3, deployed prefill and paired seeds. Use all 88 MATH and 546 Zebra, free generation to 16,384, caps scored wrong.

Bootstrap paired items for the HX advantage with RSR and its change from quad alone. Report both tasks, caps, finished errors and tok/s. This separates transferable rounding gains from rounding that requires HX.

- Upper 95% bound on HX’s advantage below 3 points, neither task clearly harmed — take DB7-RSR into joint work.
- Lower bound above 3 — prioritize experiment B.
- Unresolved — run B once.

Three points is my proposed practical margin.

**Experiment B — Test the allocation cost.**

On the same 634 items, compare the plan below with DB7-RSR and HX-RSR at equal measured memory. Add a DP using independent-write distortion to isolate temporal accumulation.

Two new arms cost **5.4 GPU-h plus an estimated 1–3 for calibration**. Freeze predictions before generation. Skip duplicate plans.

Require a positive paired 95% lower bound against DB7 and the ablation, with no resolved task reversal, to credit the model. Check the same three-point margin against HX for practical replacement. Otherwise carry the stronger benchmark-free plan forward and stop tuning on these items. Reserve fresh items for confirmation.

## 3. State allocation given RSR

Replay each legal width on benchmark-deduplicated long model traces using actual PW, quad and RSR. Hold layer inputs fixed.

With transition \(A\) and local re-encoding residual \(e\), accumulated error obeys

\[
D_t=A_tD_{t-1}+e_t.
\]

Initialize from prefill. Let \(J_t\) map read errors through gated normalization and output projection. Score

\[
C_h(b)=\mathbb E_{\rm traces}\sum_t
\frac{\|J_t(D_t^\top q_t)\|^2}{\|x_t\|^2},
\]

where \(x_t\) is the residual stream. Use finite output differences where feasible. Solve packed-byte multiple-choice DP.

Expanding the square gives transported single-write energies plus signed cross-write products. The ablation drops those products while retaining within-write covariance.

Predict fewer bits for heads where RSR cancels persistent projected errors despite large coordinate errors, more where small errors reinforce. Freeze specific exchanges disagreeing with Eq. 8 and existing \(C_w\) before spending GPU time. \(C_w\) already includes persistence. The question is whether RSR changes marginal returns.

Head additivity and relevance to accuracy remain hypotheses. Closest prior is [Chen and He’s Gramian allocation](https://arxiv.org/abs/2609.30950).

## 4. Joint KV × state

Choose state head widths and K/V widths separately per attention layer, initially at admission. Charge measured peak bytes at fixed batch and horizon including pages, scales, residual buffers, workspace and shared tables.

Use expected additional capped decode steps per request on unlabeled long calibration generations as a provisional common cost. Estimate marginal steps saved per byte through paired interventions. Measure combined moves directly to catch interactions. Check correctness separately since early wrong stops look cheap.

A static optimizer cannot beat an exhaustive best fixed split with identical inner plans. Test whether prompt information adds value.

Compare K3 with two neighboring feasible splits trading packed KV blocks for state in opposite directions. On 128 nonbenchmark prompts across three splits (approximately **1.6 GPU-h**), compare the best constant choice with a cross-fitted selector using only prefill features. Require savings beyond shuffled assignments before testing accuracy against the strongest development-selected fixed split.

## 5. Drop and doubt

Drop further KL screens, forced FP16 reserves and hand-selected swaps.

- Exact shares quantized prefill and K3. Its ceiling is informal.
- At batch 48 the shared table adds approximately 73 kB/request above 6,997,856 B. Repack and retest before claiming 7 MB all-in.
- Profile the extra 9 ms now. Shorter generation could offset encoder overhead in end-to-end throughput.
- Verify LeapQuant, STEP and PACE at feasible matched budgets before claiming best. E-0177’s 9.1/10.9 MB comparisons cannot settle that.

**The priority is establishing whether RSR makes a principled width allocator sufficient. That answer determines how much more state research is worth buying.**