# Review of fpt1

**Proof: `known`.** I checked every step against its conditions and found no counterexample to the statement under A1–A5. The decision it reaches is already in the records: keep Eq. 8, with no benchmark-free sign guarantee without value or transfer information. That is vsp1 Theorem 3 plus cst1. Every equation is a standard result, listed in §5.

**Forecast: not ready.** The first issue that changes this verdict is the precision result (6) and its predictions. They depend on A3 (a constant stopping rate per token, and a chance of being right at the finish that does not depend on when the finish happens). The supplied facts already show A3 is false for this model. E-0153 p2 also measured the time signal directly and found no gain. So eq. (6) and its numbers do not apply here, and item 3 is settled by the nonparametric zero-gain result plus p2.

## 1. Steps

| Step | Check | Result |
|---|---|---|
| 1 | Product of conditionals gives (1). With no censoring before C, the risk-set estimator equals the simple counts. | holds |
| 2 | Telescope: E_A[K_{A,t}V^B_t] = E_A V^B_t(H_t) and E_A[K_{B,t}V^B_t] = E_A V^B_{t−1}(H_{t−1}). The ends give F_A^+ − F_B^+. A1 has to supply B's execution state on A's prefixes (the cst1 review A1 point). | holds |
| 3 | Bound (4): telescope with Ṽ ∈ [0,1] on Z, and \|∫f d(P−Q)\| ≤ TV. The claim that one plan's marginals are reproduced is correct by induction on P(Z_t) = Σ P(Z_{t−1})Q_t. (5) is the triangle inequality. The ±d type-mix construction is valid. | holds |
| 4 | Qualitative; consistent with vsp1 Theorem 3 and cst1. | holds |
| 5 | I_time = (1−q)/h² + (1−q)/(h(1−h)) = (1−q)/(h²(1−h)). I_cap = C²q/((1−h)²(1−q)). R and its log form check out. Recomputed: q = 0.598 → 1.022, 0.435 → 1.059, 0.175 → 1.280, 0.254 → 1.167. The variance split r²q(1−q) + (1−q)r(1−r) = j(1−j) is correct. | holds |
| 6 | E[T \| T ≤ C] = [(1−q)/h − qC]/(1−q). For q = 0.598 this is 31,864 − 24,373 ≈ 7.49K. | holds |
| 7 | (8) is correct. The two-token reversal checks out: 0.40/0.36 → 0.48/0.576. | holds |

Step 7 is stronger than written. The ordering claim (common r plus proportional survival) still holds for a shared, non-increasing r(t). By Abel summation, F^+(C) = r(C)F(C) + ∫F d(−r), and F_A ≥ F_B at every t. That matters because p2 suggests r falls with time (see A3).

## 2. Counterexample

None. A3–A5 are all conditions inside the statement, so a record that breaks them limits scope rather than contradicting the statement.

## 3. Assumptions

- **A3 is false here (scope).**
  - In p2 §3, finished-wrong rows are longer than finished-correct rows: median 7,260 vs 5,416 tokens, with 0.22 vs 0.35 of rows under 4,096 tokens. So the chance of a right answer at the finish changes with time.
  - The derivation's own prediction 2 overshoots the mean length of correct finishes by 0.83–1.37K in the same direction for all three plans.
  - Under misspecification, a geometric fit adds bias to F^+ that can easily exceed its 1–3 % SE gain.
  - What remains in scope:
    - the zero gain of the nonparametric estimator;
    - p2's measured ratios: hazard z over accuracy z, median 1.00 / 1.02, sign test p = 0.41 / 0.17.
- **A5 / (8) certifies nothing at recorded survival levels.** S_B(s) ≥ q_B (the worse plan's cap rate), which is 0.17–0.60 in p39 and p71. Recorded gaps are mostly the cap difference (312 of 319 pairs), so Δ(C) < q_B. A certificate would need Δ(s) > S_B(s) ≥ q_B. The derivation should say this, not leave it as an obligation.
- **A2 and A4** are used and stated exactly. A4 has no benchmark-free check, which is the known transportability limit.
- **A1** carries the cst1-review point about replay determinism.

## 4. Consequences

Keeping Eq. 8 and the scoped (b) follow from the statement. The proposed CPU test of the precision question repeats E-0153 p2 §3, which already used Mantel–Haenszel hazard and restricted mean length with item-cluster SE. Only the held-out test of time shape and proportionality is new.

## 5. Value

- (1) is the Aalen–Johansen cumulative incidence.
- (3) is the performance-difference lemma (Kakade & Langford 2002), already used in vsp1 step 1 and cst1 step 1.
- (4) is the simulation lemma, as in cst1 step 2.
- (5) and the non-identification argument are the transportability result (Dahabreh et al.).
- (6) is the Fisher information for type-I censored versus quantal data (the cited paper).
- (7) is the truncated-geometric mean.
- (8) is a trivial bound.

The checked arithmetic is correct: 7,864,320 tokens, 0.36 GPU-h, 85 candidates, 3.3–4.9 and 4.8–7.0 points, 77.8 %. The only new content is the R values at recorded cap rates, which rest on A3, and A3 is false here.

## 6. Design

`none` has a valid blocker: no validated per-width transition kernel and no bound on the verdict transfer error. The conditional synthetic A/B exchange is the same paired-rollout selector as vsp1 and cst1.

```proof_review
verdict: "known"
points: [{at: "A3 | step 5 | predictions 1-2", issue: "A3 is contradicted by supplied facts: p2 §3 finished-wrong rows are longer than finished-correct (median 7,260 vs 5,416; <4,096 share 0.22 vs 0.35), so r varies with time, and the derivation's own geometric fit overshoots correct-finish mean length by 0.83-1.37K in the same direction for all three plans. Eq. (6) and its gains of 1.02-1.28 do not apply; a geometric estimator adds bias that can exceed its 1-3 % SE gain.", fix: "Answer task item 3 by the nonparametric zero-gain result plus p2's measured z-ratios (1.00/1.02, no gain); keep (6) only as a conditional formula, not a prediction."},
        {at: "step 7 | A5", issue: "(8) can never certify a recorded pair: S_B(s) >= q_B (0.17-0.60 on record) while recorded gaps are mostly the cap difference, so Delta(C) < q_B; a certificate needs Delta(s) > S_B(s). Separately, the order claim holds more widely than stated: a common non-increasing r(t) with proportional survival suffices (Abel summation), which matches the p2 direction.", fix: "State that a worst-case short cap is vacuous here. Base any short-cap use on proportional survival plus common non-increasing r, tested on stored rows at 4,096/8,192/12,288."},
        {at: "statement | consequence", issue: "Every result is standard: Aalen-Johansen (1), performance difference (3, already in vsp1/cst1), simulation lemma (4, cst1 step 2), transportability (5), type-I censored Fisher information (6), truncated geometric (7). The decision to keep Eq. 8 with no benchmark-free sign guarantee restates vsp1 Theorem 3 and cst1.", fix: "Cite these results and present fpt1 as the competing-risk restatement. Claim as new only a test that p2 has not already run."},
        {at: "design deciding_test", issue: "The CPU test of the time signal's precision repeats E-0153 p2 §3 (MH hazard, restricted mean length, item-cluster SE).", fix: "Limit the CPU step to held-out time-shape, proportionality and block-Markov residual tests."}]
counterexample: "none"
scope: "(1)-(5) and (8) are exact for any two plans with the same inputs, cap and scorer, given A1, with B's execution state defined on A's prefixes. (4)-(5) certify signs only with a measured epsilon and delta_AB, and neither is available. (6)-(7) do not apply to the recorded MATH runs because A3 fails; the nonparametric zero gain and p2's measured null cover precision. (8) is vacuous for all recorded pairs; a short cap needs proportional survival plus a common non-increasing r(t), which is untested."
open: [{assumption: "A2 (block reduction, epsilon_A, epsilon_B)", decision_it_changes: "whether any per-head width-to-transition cost can exist, answer (a) vs (b)", cheapest_check: "data in hand: label blocks (working/checking/looping via 16-gram repeat) on stored p4 generations, fit block kernels on one item half, test history and plan residuals on the other"},
       {assumption: "A4 (delta_AB)", decision_it_changes: "whether a synthetic-problem order transfers to the verdict", cheapest_check: "argument: no benchmark-free bound exists; only a frozen synthetic forecast checked on a new verdict"},
       {assumption: "proportional survival + common non-increasing r(t) (replacing A3 for ordering)", decision_it_changes: "whether a shorter cap preserves plan order and cuts generation cost", cheapest_check: "stored p4/p71 rows: cause-specific curves per plan, time x plan residuals, rank agreement at 4,096/8,192/12,288 vs 16,384 on held-out items"},
       {assumption: "A1 (replay determinism of packed state)", decision_it_changes: "whether the A/B exchange test measures the term in (3)", cheapest_check: "replay one non-benchmark prefix under two batch compositions and compare packed bytes"},
       {assumption: "A3", decision_it_changes: "none any more: already false on record", cheapest_check: "already settled by p2 §3 length-by-cause medians"}]
design: "none: blocker valid (no validated per-width transition kernel, no verdict transfer bound); the conditional synthetic A/B exchange reduces to the paired-rollout selector of vsp1/cst1"
predictive: "not ready: prediction 1 depends on A3, which is false on record; prediction 2 is a post-hoc misfit (geometric overshoots 0.83-1.37K) with no cluster SE; prediction 3 (77.08 %) is the same no-change forecast as the three-cell rival. No derived prediction for a width exchange, and no held-out fact where the model and Eq. 8 / C_w / NLL diverge."
```
