I've finished reading and the sources check out. Writing the proposal.

# Price state and KV lowering against the W16 original, not the W4 exact-state model

## 1. Evidence

- **The fixed state plan is what wins or loses.**
  - KV lowered when memory is full beats static plans: SP +6.5 (question.md:188) and AL−AP +13.4 natural (question.md:209). It is level with PM-KVQ at 16K, +0.8 [−0.9, 2.5] (question.md:227).
  - Every joint arm that holds the state above the final plan loses:
    - JS −1.1 and JB −1.9 (question.md:188, 190).
    - J −2.1, already −4.9 before anything is lowered (question.md:226).
    - 8 bit + PW first, then HX1017: −7.8 [−11.7, −3.9] on 410 hard items, behind before any lowering (question.md:228, facts.md:7).
- **Closer to the W4 exact state is not better.**
  - I7 has 0.40 of HX1017's KL to the exact state and loses 10.6 [7.4, 13.7] (question.md:193).
  - G8 has KL 3.8 against 26 and is −4.4 [−7.0, −1.8] natural on the hard panel (question.md:186, 203).
  - The exact state scores 77.0. HX1017's mean write law without rounding noise scores 84.4 (facts.md:5; question.md:163).
  - Step 103 checked the joint prices (G / I / S) only against KL to the W4 exact state (question.md:184, 189).
- **What carries the lead.** The mean law (retention) carries 1.01 of HX1017's lead over DB7 (question.md:160, 165). The residual on top of it acts by its size (question.md:141), and successive write errors are close to independent (question.md:139).
- **The W4 exact-state model is not the original.** BF16 against W4 weights, both exact state: right +7.5 [1.2, 14.4], 765 fewer tokens (question.md:77). The user defined "the original" as W16 (user_words.md:72, G-37).
- **Literature.**
  - [PM-KVQ](https://arxiv.org/html/2505.18610v2) prices a KV block as s = ‖G_K⊙(K−Q_b(K))‖₁ + ‖G_V⊙(V−Q_b(V))‖₁ against the unquantized cache, and its paper says "all model weights in our experiments are in BF16". So in its own setting the reference is the original model. Our W4 port silently moved that reference to the W4 model.
  - [QEP (2504.09629)](https://arxiv.org/html/2504.09629v3), Eq. 5, fits layer l by min ‖W_l X_l − Ŵ_l X̂_l‖²: the target is the full-precision output, so downstream choices may cancel upstream error.

## 2. Question, then problem

The question in question.md:3 ("why HX1017") matters to the goal only through one decision: what price the joint allocator uses to trade state bytes for KV bytes over time.

- If the price's reference is wrong, every joint score inherits the error and the dynamic joint arm cannot win.
- If the reference is right, the problem is elsewhere: the state is best held fixed and all the dynamics go into KV, which the records already support.

**Problem.** The best methods all take the W4 exact state as the target. Its KL is minimal there, so the first-order term vanishes and every state perturbation prices ≥ 0 ("more bits are never worse"). That ordering is reversed three times on record (I7, G8, 8-bit first).

**Gain bound in the goal's units, at equal memory with the same KV rule:**
- 634 development items: KI−KB −10.6 (I7 lowest KL against HX1017, question.md:193), noise about ±3 at one seed.
- Hard panel: PI−PB −9.0 [−13.0, −5.0] (question.md:197).

**Cheapest settling measurement, no accuracy.** Generate 32 calibration maths texts (non-benchmark prompts) with the W16 model and exact state, to 4K tokens. Teacher-force each W4 plan whose accuracy is on record (about ten), at 2-bit KV off. Compute the token-mean KL(W16 ‖ W4+plan) next to KL(W4-exact ‖ W4+plan).

- Plans: exact, HX1017 real, HX1017 law without noise, HC, DB7, I7, G8, E32, W32, A2u, F1.
- Cost: about 1 GPU-h on the step 103/104 replay tools, with the teacher swapped.
- On record, step 104's 32 texts resolve KL ratios to about ±4 % (question.md:182).

## 3. Hypothesis

**Cause.** W4 weights shift the recurrence; the loss of old content in HX1017's heads partly cancels that shift. The W4 exact state is therefore a biased target, and its KL counts a cancelling error as damage.

**Prediction.** KL to W16 orders the plans by natural accuracy: noise-free HX law < HC ≈ exact < G8 < I7 < DB7. KL to W4-exact gives I7 < HX.

**Rival.** The gain lies beyond the original. HC beats the uncompressed original on maths, +8.6 [1.7, 16.1] (question.md:149). Then KL to W16 orders the plans like KL to W4-exact, because the W16–W4 gap is small next to the state errors.

**What kills mine:**
- Spearman(KL_W16, natural right by 8,192) is no better than Spearman(KL_W4exact) by at least 0.2, or
- the noise-free HX law is not below the W4 exact state on KL_W16.

## 4. Idea: the same joint lowering, priced against the original

**Kept as is.**
- Ledger and units: KV blocks 4→3→2; state heads from 8 bit + PW down to {2, 3, 4, 6, 8}; no groups.
- The step-103 signed price "I" (one signed product per state write).

**Changed: the reference.** Price each lowering by its change in KL to the W16 teacher, to first plus second order:

price(u, b) = ḡ_u · μ_u(b) + ½ tr(F_u Σ_u(b))

- μ_u(b) is width b's mean-law displacement of head u's state (retention bias), measured from the codec on calibration text, as in the mean-law runs.
- Σ_u(b) is the covariance of the residual on top of the mean law.
- ḡ_u is the gradient of KL(W16 ‖ W4) with respect to head u's state, averaged over writes.
- F_u is the Fisher block. KV blocks get the same form, with μ ≈ 0.
- Against the W4-exact reference ḡ ≡ 0 and the price falls back to today's. Against W16, ḡ ≠ 0, so a retention change can have a negative price.

**Search.** Whenever the ledger is full, apply the lowering with the least price per byte freed. Units with a negative price are lowered at token 1. One gradient pass on calibration text gives ḡ and F; the decision costs nothing at run time.

**Concrete case: FH against KV-only (question.md:228).**
- Today's price gives 8 bit + PW about 0 against HX1017's 26e-3. So the allocator spends 7.6 MB on the state first (14.6 against 7.0 MB, facts.md:4), and the arm is behind 5.9 points before anything is lowered.
- Under the W16 price, if ḡ·μ < 0 in the heads HX1017 lets go (the 16 or 22), those heads cost more at 8 bit than at their HX widths. The allocator holds them low from token 1 and gives the 7.6 MB to about seven 4-bit KV blocks.
- That is the KV-only arm (42.0) on this case, reached without accuracy.

**Scores.**
- Incumbent: KV rule + HX1017, 81.9 dev, 42.0 hard (facts.md:5–7).
- Mine: unknown. Measure §2 first. If it passes, build the plan on the 410 hard items at 60.2 MB, natural answers grouped by the original's length. Run cost is about 3 GPU-h one seed on Slurm, same codec, same tok/s.

**Retire it if** its state plan is not above E32 (71.0) or its joint arm is not ≥ the KV-only arm minus 1.5 on the hard items.

**Simplest control.** The published slowest-heads forgetting rule (2612.29580; A2P 89.1 against 93.8, question.md:150). If the W16 price just picks slow heads, A2P gives the same gain.

**Nearest method.** QEP decides weight rounding against the full-precision output, given an upstream quantized input. Here the target is also the full-precision model, but the decision is runtime state/KV widths over generation time, with a signed first-order term that QEP's squared objective does not need.

**Repeats.** This is not ops1 / Eq. 8 at K3 (tried.md:38, 25). Those kept the quantized model as the reference, which is exactly what this idea changes.

**Scope risk.** Charter §3 excludes J variants, including other KL forms (CHARTER.md:62). Here the KL to W16 serves only to check the price, and the price itself is a gradient price, which the user called the natural score for a recurrence (user_words.md:196, 226). If the researcher reads it as a J variant: Needs the user: allow KL to the W16 original on maths calibration texts as the check of the joint price; lifts CHARTER.md:62; cheapest check that it is worth it: the §2 measurement (1 GPU-h).

Sources:
- [PM-KVQ, arXiv 2505.18610 (HTML v2)](https://arxiv.org/html/2505.18610v2)
- [QEP, arXiv 2504.09629 (HTML v3)](https://arxiv.org/html/2504.09629v3)
- [QEP abstract page](https://arxiv.org/abs/2504.09629)
