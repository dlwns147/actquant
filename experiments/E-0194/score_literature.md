# How published work prices a unit under interaction, recurrence, noise and a falling budget (2026-12-30)

Read-only search. OPENED = full text read or searched (HTML or PDF); every number below comes from there. ABSTRACT / LISTING = not opened. "Not found" means not found in this search, not proven absent. Links: https://arxiv.org/abs/<id> unless given. X = our present score.
[own] = our arithmetic or our records, not a claim of the paper.

## Short answer
- (a) Three published ways exist: the gradient taken again at the quantized model (ScaleBITS), a price averaged along the path from exact to quantized (SaturQ, PQI), pair terms added to the unit's own term (CoCurve, CLADO). None of the ones opened prices a recurrent state.
- (b) A rewritten state is priced by an adjoint or Gramian on the EXACT trajectory (GGA+PW, 2609.30950) or by decay alone (STEPQuant).
- (c) The nearest answer to noise is "gradient for all units, exact measurement for a few, correct by the residual" (Guided-AP).
- (d) The nearest answer to a falling budget is greedy with the price taken again from the model as already cut (LADDER, GISP), both on weights.
- Best transfer: re-price the STATE at the plan the queue has reached, against the clean teacher. Our own test closed this for KV only.

## Theme (a): the price when other units are already compressed
**SaturQ**, 2607.12266v2, 20 Nov 2026, OPENED. Mixed precision for LLM weights and activations.
- Score: f(S) = g(sum_i b_i), g(u) = c(1 - e^-u); Aumann-Shapley share phi_i = int_0^1 <grad_{y_i} F(t), delta_i> dt; the marginal is c a_i prod_{j in S}(1 - a_j).
- Base: the whole path from full precision to all units quantized, moved together.
- Evidence: KL 11 to 23 % below a gradient allocator at 4.2 to 6.0 bit (Qwen3-30B-A3B; .0302 against .0357 at 5.0). Sums of isolated prices are 5.9x / 3.5x the shares. Quote: "the sensitivity of a unit saturates as more units are quantized". Limit: "the coverage model cannot represent units that cost more together than apart"; with one g the ORDER by b_i does not depend on the base [own].

**ScaleBITS**, 2602.17698v1, 6 Feb 2026, OPENED. Weights only. NEAREST to "X's price at the reached plan".
- Score: s_i = |L(w^Q + dw_i) - L(w^Q)| ~ |g(w^Q)^T dw_i|. Base: the CURRENT quantized model; gradient again each round of a batched greedy (16 to 36 rounds).
- Evidence: truth = one layer put back with the rest quantized; the authors show it as a plot, with no rank coefficient. Zero-shot 35.61 -> 64.72 on Llama-3-70B at 2 bit is against UNIFORM rounding, not against the same method with the full-precision gradient. Quote: "In contrast, the full-precision estimate fails to produce meaningful rankings." Limit, their words: "the collapsed activations and unstable gradients lead to unreliable sensitivity estimates" at extreme low precision.

**PQI**, 2503.01901v1, 28 Feb 2025, OPENED. Weights.
- Score: v = (1/N) sum_i |grad F(w + (i/N)(w~ - w))|, dF = v^T |w~ - w|. Base: the straight path from exact to quantized.
- Evidence (Llama-3.2-1B, all layers): actual loss change 1.00e-1; first order at the exact point 8.92e-4, second order -6.05e-5; signed path integral with 32 steps errs by about 1.6e-4. Quote: "previously sensitive weights may lose importance after quantization, and other non-sensitive weights may emerge as sensitive."
- Caution [own]: its single-layer changes sum to about .093 against .100 jointly, so here first order fails in SIZE, not because layers interact.

**CoCurve**, 2607.17568v2, 25 Sep 2026, OPENED. Structured pruning.
- Score: D(u|S) = 1/2 H_uu + lambda sum_{v in S} H_uv, over cost; H = Fisher-weighted Gram of the logit changes of single FINITE cuts. Base: unit effects from exact, cross terms with what is already cut.
- Evidence: 62.4 with cross terms against 55.5 with the diagonal only (InternVL3-8B, 30 % cut); LLM test KL lower by .049 / .240 at 20 / 30 %. Quote: "Because the incident-edge sum changes with S, the ranking can change after every pruning step."
- Its Lemma 1: the gradient of KL to the teacher is zero at the exact model, so first order there says nothing; at a lowered plan it is not zero.

**CLADO**, 2307.05657v2, 8 Apr 2025, OPENED. Vision networks.
- Score: O_ij = L(w+D_i+D_j) + L(w) - L(w+D_i) - L(w+D_j) in an integer quadratic program. Base: exact, pairs. The matrix must be made positive semidefinite because noise makes it indefinite.
- Evidence: ResNet-34 at 8.87 MB 44.40 against 9.96 (HAWQ) before retraining, 72.34 against 72.00 after.

Also OPENED: CoopQ 2509.15455v2 (12 Dec 2025; permutation Shapley from high uniform bits, about 18 h for 100 orders); CASA 2609.25916v1 (22 Sep 2026; bound on adjacent-layer cross terms, 2.25 bit perplexity 28.15 -> 22.41); JAB 2609.34866v1 (28 Sep 2026: "a gradient-based score must be evaluated off the float point"); EvoPress 2410.14649v2 (1 Jul 2025; whole-configuration KL: "error monotonicity does not hold generally for LLM compression"); HeadWiseKV 2609.02029v2 (14 Dec 2026).

**Counter-evidence (weigh it equally):**
- HeadWiseKV: KV windows chosen given the earlier layers' cuts keep 2.44 points less KV than independent choice, at similar scores: a small gain.
- LoopKV 2611.04137v1 (3 Nov 2026), OPENED: sums of one-cell KL from the exact base follow the plan's KL at correlation .98. Additive prices work for KV.
- 2609.30820v1 (25 Sep 2026), OPENED: Hessians collected again from the quantized rollout of a looped transformer: +0.37 points [-2.31, 3.10].
- Shin 2611.38968v1 (28 Nov 2026), OPENED: joint minus KV-alone minus state-alone = +.03 to +.05 nats at 4 / 4 bit on 0.8B and 2B, about zero at 9B.
- [own] Step 275: KV prices with all KV at 3 or 2 bit keep the order (.988 / .979; two text halves .971), gain at most 1.5 %: dead. State base stayed exact.

## Theme (b): error fed back through a recurrence
**GGA+PW**, 2610.39931v1, 29 Oct 2026, OPENED. Our baseline and X's parent.
- Score: C_{u,b} = 1/(2N) sum_t ||G_{u,t} . dS_t^(b)||_F^2, with the adjoint G_{t-1} = A_t^T (q_t g_t^T + G_t). Base: full-precision trajectory, one head at a time.
- Evidence: +19.48 / +29.84 points over STEPQuant at 4 bit (4B / 9B). Its own one-head KL (256 steps) at the chosen widths is .21 % HIGHER than STEPQuant's: one-head KL did not see the gain. Quote: "the joint effects of persistent quantization are examined separately".

**STEPQuant**, 2609.38169v2, 19 Nov 2026, OPENED.
- Score: E_t = A_t E_{t-1} + eps_t; cost L_u d_u(b), L_u = sum_{j<H} exp(2 j l_u), l_u = mean log retention. Base: exact inputs and gates ("For identical inputs and gates").
- Evidence: 6-bit three-task mean 44.73 with L_u = 1 -> 75.63 with L_u (Qwen3.8-27B, ablation). No comparison with a gradient; GGA+PW later beats it.

**Observability Gramian allocation**, 2609.30950v1, 25 Sep 2026, OPENED.
- Score: Gamma_i = (1/C) sum_l E[(Phi_l^T q_{tau+l})_i^2]; minimise sum_i c_i 2^(-2 b_i), c = Gamma R^2. Base: linear noise on the exact trajectory.
- Evidence: Kimi excess NLL with a write-back every C=1 token (4 bit) +.034 against .047 (range) and .072 (relative range); at C=16 (2 bit) .022, against .019 for a plain write-back factor without the read term; with decay shuffled over heads .082, uniform widths .167. On Qwen3.6-35B a one-bit floor for each head lost to uniform (.219 against .057). Quote: "Exogenous inputs are a local approximation".

**Corrected Fisher**, 2612.12939v1, 8 Dec 2026, OPENED.
- Score: the GGA price times c(tau_h, W)^2, for damage beyond the window W of a head with memory tau_h. Base: exact.
- Evidence: GDN-1.3B at 4 bit, RULER2K 41.59 -> 45.78, against 45.82 with a true 32K window; mean of tasks 35.22 -> 36.63 (32K: 37.64). A gain over the PLAIN gradient score, by horizon only.

**Outer-loop re-linearisation (weather), incremental 4D-Var**, Bonavita et al. 2018, https://npg.copernicus.org/articles/25/713/2018/, OPENED (PDF).
- Method: tangent-linear and adjoint models are taken again on the updated NONLINEAR trajectory at each outer loop. Base: the current estimate. Quote: "nonlinearities become smaller at each successive outer loop". No guarantee of the global optimum.

Also OPENED: 2610.15139v2 (20 Oct 2026; scale-to-state feedback; tying the scale to the exact state cuts excess NLL 5.39 -> 3.57, so two thirds of the damage stays); 2611.01864v1 (1 Nov 2026; rounding errors of successive writes reinforce); minimal seed 1009.0628 (2010; the most growing finite disturbance differs from the linear one: "the addition of nonlinearity to the analysis can substantially change the prediction"); CoBRAS 2207.14387v4 (12 Apr 2023; state covariance with gradient covariance in place of Gramians); chaotic adjoints 2612.08344v1 (4 Dec 2026: "unbounded sensitivities in the presence of chaotic flows"). Noise shaping: LISTINGS only; no head-wise bit choice by a noise transfer function found.

## Theme (c): noisy, heavy-tailed measurement
**Guided-AP**, 2610.27393v1, 19 Oct 2026, OPENED. Circuit analysis.
- Score: D_i if measured, else g_i + c_i, c = median over a few exact measurements of (D - g). Base: clean model, one unit.
- Evidence: up to 26 % lower error at equal compute within a prompt, 75 to 79 % across prompts. Quote: "Using the same measurements directly as average effects is 6 to 15 times worse, so the gain comes from modeling the errors."

**Difference estimator (gradient as control variate)**, Quiroz et al., 1404.4178v6, 1 Jan 2018, OPENED. Statistics.
- Score: l^ = sum_i q_i + (n/m) sum_{sampled}(l_i - q_i), q = Taylor proxy; unbiased, variance n^2 s_d^2 / m, s_d = spread of the RESIDUAL. Helps only if proxy and truth correlate. Quote: "the variance reduction from control variates has a dramatic effect". No paper found that uses it for the finite KL of a quantization plan.

**Second-order screen**, 2611.12634v1, 9 Nov 2026, OPENED.
- Score: KL ~ 1/2 D^T F D. Evidence: 5 % of sequences carry up to 24 % of it, tail index 1.7 to 2.4; trimming 5 % brings 10 of 12 cells within 15 %. Base: exact. Quote: "Relative predictions hold ... while absolute predictions are heavy-tailed." (shortened)

**Optimizer's curse**, Smith and Winkler 2006, Management Science 52(3), https://gwern.net/doc/statistics/decision/2006-smith.pdf, OPENED (PDF).
- The best of n noisy estimates is overestimated: by .85 sd with 3 equal options, 1.54 sd with 10. Fix = posterior mean; ranks change when the noise differs by option.
- A queue over 832 units is this case. No bit-allocation paper found that corrects for it.

**COMs**, 2107.06882v1, 14 Jul 2021, OPENED. Predictor fitted with the penalty alpha (E_found[f^] - E_data[f^]) on points its own search finds. Never tried on bit plans, as far as found.
Also OPENED: common random numbers in selection (Chen, WSC 2001, https://informs-sim.org/wsc01papers/053.PDF); KL Lens 2604.13440v1 (15 Apr 2026; one-component KL beats MSE / SQNR on SSM-Transformers, no gradient comparison); 2606.09899v2 (5 Nov 2026; second-order patching, 72 to 90 % lower error on heads, but overshoot in one case).

## Theme (d): a budget that falls
**LADDER**, 2610.28773v1, 20 Oct 2026, OPENED. Weight pruning.
- Score: q_l^(r) = (m_cand - m_base^(r)) / z_l^(r), measured loss a freed weight. Base: the model as already cut; greedy, nested.
- Evidence: Qwen3-0.6B, 80 %: perplexity 208.7 against 1612.8 (best rival); Llama-3.2-1B 378.1 against 458.5; the nested path beats separate searches at the top sparsity by 8.6 to 15.6 %. Weaker or level at low sparsity. No plain-gradient rival. Quote: "Since candidates are assessed based on the current committed state, each decision incorporates the interactions evaluated up to that point."

**GISP**, 2510.18030v2, 27 Apr 2026, OPENED. Structured pruning. CLEANEST evidence for re-pricing.
- Score: I = |dL/dtheta_{k-1} . theta_{k-1}|, taken again at each step k. Base: the model as already cut.
- Evidence, SAME score once against 32 steps at 50 %: perplexity 159.47, lower by 92.82 with steps.

**PM-KVQ**, 2505.18610v2, 11 Jul 2026, OPENED. Our baseline.
- Score: s_{i,b} = ||G_K . (K - Q_b K)||_1 + ||G_V . (V - Q_b V)||_1. Base: exact, once; widths by integer program, then 16 > 8 > 4 > 2 when memory is full. No price is taken again.

**Downshift**, 2612.18060v2, 20 Dec 2026, OPENED. Nested KV codes; demotes "the requests that free the most blocks", a drop order calibrated offline. No price given what is already lowered.
**Incremental knapsack**, Disser et al., 2106.14454, 28 Jun 2021, OPENED (PDF). One order good at every capacity: competitive ratio at most max(3.293 sqrt M, 2M), at least max(2.449, M), where single items are worth between 1 and M. Even at M = 1, items worth more together than apart can rule out a good nested order.
ABSTRACT or LISTING only: RateQuant 2605.06675, RDKV 2605.08317, GAMMA 2605.18475, ARKV 2603.08727, JacQuant 2605.25469. From our files, not opened again: KV-COBRA 2609.24298, MultiAlloc 2610.18642.

## What is already published (claim to nobody as new)
| | published |
|---|---|
| (a) | gradient at the current quantized model (ScaleBITS); path price (SaturQ, PQI); price given what is cut (CoCurve, CoopQ, LADDER); gradient off the float point (JAB) |
| (b) | adjoint price of a state write (GGA+PW); Gramian and decay prices (2609.30950, STEPQuant); horizon correction (2612.12939); reinforcing errors (2611.01864) |
| (c) | few exact measurements correcting gradients (Guided-AP); trimmed KL (2611.12634); the curse and shrinkage (2006); pessimistic predictors (COMs) |
| (d) | greedy with prices taken again on a nested path (LADDER, GISP); lowering KV when memory fills (PM-KVQ, Downshift) |

## Not found for a recurrent state plus KV under a falling budget
1. A state price taken on the trajectory of the plan already reached (state AND KV lowered, scale feedback included), against the clean teacher.
2. One damage-per-byte price for state heads and KV heads together, taken again each time a fixed memory fills during generation.
3. A finite KL of a whole state + KV plan measured with the gradient price as control variate, or any correction for the search picking its own errors.
Joining known parts is not by itself a contribution: the loss each removes must be shown over X, and over X with the simplest fix (one refit).

## Best candidates to transfer
**1. Re-price the state at the reached plan (ScaleBITS + GISP + outer loop).** Run the lowered plan; take the derivative of KL to the clean teacher along each next cut's real write error, plus the squared term; 3 or 4 stages, not every step.
- Why: first order is no longer zero there and carries the cross terms with everything lowered; it is the one base we never tested. The base is the queue's own plan, never an all-2-bit model.
- Strongest reason to fail: the same step was dead for KV, and null in 2609.30820; and at low state widths scale feedback makes a straight-through gradient unreliable (ScaleBITS warns of it).
- Kill test: state order at the reached plan against X's no further apart than two text halves, or held-out KL gain under 3 %.

**2. Gradient as control variate for whole queues (Guided-AP + difference estimator + common texts).** Price of a plan = X's price over many texts + mean(measured - price) over a few; compare two queues on the SAME texts; shrink differences by their noise.
- Why: keeps the gradient's low variance and removes its bias (all-2-bit overpriced, some mixed plans 2 to 4 times under).
- Strongest reason to fail: the saving needs a high correlation text by text, and X's price has followed answers at .05 where whole-plan KL had .905 [own]. The residual keeps the heavy tail (three tokens hold 37 to 92 % of a text's KL), and trimming may drop those very tokens.
- Kill test, on files: variance of (measured - price) differences not below that of measured differences.

**3. Predictor refitted on the plans its search picks, with pessimism (LADDER's measured path + COMs), using the derivatives of 1 as extra data.**
- Why: random-cut fits failed by exactly the curse COMs treats; one backward pass at a picked plan gives a slope for every unit, not one number.
- Strongest reason to fail: pessimism pulls the search back to X, and gains of a few per cent lie under the noise of a few texts; the slopes inherit every fault of 1.
- Kill test: picks stop improving on fresh texts after two rounds.

**Order: 1, then 2 as its measuring tool, then 3.** Not advised: SaturQ's coverage curve (one g keeps X's order and cannot express errors that compound); pair tables (832 units = 345,696 pairs, each noisier than a single).
**Limit for all three:** they lower KL to the uncut model. A state cut that helps maths and hurts puzzles has a sign no KL carries; lower KL alone is no proof of more right answers.
