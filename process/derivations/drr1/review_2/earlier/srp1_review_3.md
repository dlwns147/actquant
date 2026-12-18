**Verdict: valid.** Every step follows from the assumptions as stated, and I could not build a counterexample that satisfies A1–A11. Three things limit it. A5 and A6 quietly treat two different quantities as the same thing. The stated bound (m_R ≥ 0.396) is much weaker than the model actually implies (≈ 0.70). And the one named prediction makes the same choice as 2K Eq. 8, so it does not change the D1 decision.

## 1. Steps
I rechecked the following, and all hold:
- **Theorem 1:** squaring the recurrence.
- **Theorem 2:**
  - (1+x)/(1+y) = k.
  - The secant-slope inequality for a concave u^p. For x > y, (1−x^p)/(1−x) ≤ (1−y^p)/(1−y).
  - The difference term 2(1−k)y/(1−y).
- **Theorem 3:** m = (1−r)/(1+r). Its sign convention matches p4: Δ = [c_i(6)+c_j(4)] − [c_i(4)+c_j(6)].
- **The numbers in steps 8 and 9:**
  - r = 0.77936, r′ = 1.12993, 2r−r′ = 0.42879, m_R ≥ 0.3998.
  - With rounding, the worst case is 0.397. The text says 0.396, which is conservative and fine.
  - ε < 0.3998, and ε = 0.2 gives 0.217.
- **Theorem 4:** ‖Ŝ_t‖² = ‖y‖²(1+2uc+u²), the λ minimiser, and the product bound.
- **Remaining steps:**
  - The thresholds 1.001125 / 1.000562 / 1.000141, 3824^{1/4096} = 1.002016, and 0.00313 / 0.0063.
  - The union bound in §7.5.
  - The phase estimator in §9.3 and the stability condition in §9.2.
- **No step proves less than it claims.** The proof's step 5 (the derivation's §5) relies on A5 and A6 using the same a_h. That is an assumption, not a missing step; see §3 below.

## 2. Counterexample
None under A1–A11 as written. One does exist if A5's a_h is read as a property of the state dynamics, as the derivation's own justification for A5 (STEP/PACE geometric lifetime) does:
- Put all of h29's 4→6 gain on the 44 cuts where both windows are cut short at the trace end.
- Then ρ₂₉ = G(4K)/G(2K) = 1 for any decay a₂₉.
- Give h1 untruncated cuts with x = 0.45, so k = 1.45, as observed.
- Now take a₂₉ > a₁. The ratio (1−a₁²)/(1−a₂₉²) is greater than 1, so G^R ratio > r and m_R < 0.124. If a₂₉ is close enough to 1, m_R < 0.
- This is consistent with every p4 aggregate.

## 3. Assumptions
- **The same a in two roles (not stated, and needed).** A5's a_h is whatever fits the 2K→4K gain ratio. A6's a_h is the coefficient of the error recurrence. Step 5 needs them to be equal.
  - In GDN, A_t = (I − β k kᵀ) D_t has many modes. The decay weighted by sensitivity and the decay weighted by error energy need not agree.
  - p4's windows are not pure horizons. 44 of 237 cuts are identical in both windows, and 77 hit the trace end at 4K. So ρ_h mixes truncation with decay, and does so differently per head.
  - Scope that remains: cuts where both windows are complete (193 − 77 = 116).
- **A6 conflicts with the candidate's own rationale.** The gate required keeping the systematic, uncentred injection. A6's orthogonality assumption, E[E_{t−1} ξ_t] = 0, discards exactly that.
  - E-0139 p1 shows that stuck cells are tied to the replay/one-step price ratio. The Spearman correlation is −0.77 at width 2 and −0.82 at width 3, which suggests E and ξ are correlated in a head-dependent way.
  - So ε_h is head-dependent and has an unknown size. Scope: heads and widths where that correlation is shown to be small.
- **A7 assumes most of its conclusion.** A lower bound on c_t over 4096 future writes is close to the growth claim itself. Theorem 4 is the trivial lower-bound counterpart of LoReS Prop. 2. It decides nothing about h16 until the constants exist, and the derivation admits this.
- **A11 does not bear on the cost model.** The 6↔8 check (24.65 predicted vs 23 observed) shares heads and traces with the fit, and no decision depends on it.

## 4. Consequences
- **"Keep the 2K Eq. 8 DP" follows.**
- **The task asked for more and does not get it.** It wanted what the model predicts that Eq. 8 or GGA+PW do not: which heads, which widths, and when a low width is unstable.
  - The only named prediction (m_R ≥ 0.40 for h1/h29) picks the same plan as 2K Eq. 8. It only differs from 4K Eq. 8.
  - No instability prediction names a head.
- **The model could already predict a full plan.** Under A5–A6 it is fully specified per head: R_h(b) = (1 − a_h²)·A_h(b), with a_h from each head's own ρ_h = 1 + a_h^{4096}, which p4's E and F4 tables already contain. Solving the DP at 4.45 and 5.78 bits/value on CPU would name the heads and widths where it departs from Eq. 8.

## 5. Value
- **Mostly known.** Under A5–A6 the model is Eq. 8 divided by a per-head effective lifetime. That is the STEP lifetime × distortion form, and Theorem 1 is PACE's steady-state relation run backwards, as the derivation itself says.
- **What is new:** fitting a_h from two horizons, plus the concavity bound. Both are elementary, but the prediction they give is new and can be refuted.

## 6. Predictive readiness
**The bound is loose.** For a fixed k, the most (1−x^p)/(1−y^p) can be as H → ∞ is the maximum of ln x / ln y.
- With k ∈ [1.447, 1.454], this maximum is about 0.228, reached near y ≈ 0.1.
- So the model actually implies G^R ratio ≤ 0.78 × 0.228 ≈ 0.18, which means **m_R ≥ ≈ 0.70**.
- A measured margin between 0.40 and 0.70 would pass the stated refutation test even though it contradicts A5–A6.

**Other gaps:**
- No fact already in hand is predicted without being fitted.
- The uncertainty in the p4 margins themselves is not given (the margin from each half of the traces is not reported).

```proof_review
verdict: "valid"
points: [{at: "A5/A6 (step 5)", issue: "The same a_h plays two roles. In A5 it is fitted to the 2K→4K snapshot-gain ratio; in A6 it is the error-recurrence coefficient. Step 5 needs them equal, and nothing states it. p4's windows are not pure horizons: 44/237 cuts are identical in both windows and 77 hit the trace end at 4K. So ρ_h mixes truncation with decay, differently per head. If all of h29's gain sits on truncated cuts, then ρ29=1 for any a29, and m_R can be <0 while every p4 aggregate is unchanged.", fix: "State the identification as its own assumption. Recompute r and r' on the 116 cuts where both windows are complete, or replace 1+a^{2H} by the truncated-window sum."},
 {at: "statement (step 8)", issue: "The bound (1-a_i²)/(1-a_j²) ≤ 2-k is far from tight. For H large the maximum over y is max ln x/ln y ≈ 0.228 at k≈1.45, so A5–A6 actually imply G1^R/G29^R ≤ ≈0.18 and m_R ≥ ≈0.70, not 0.40. A measured m_R in (0.40, 0.70) would refute the model yet pass the stated refutation test.", fix: "Use the tight maximum, or a point value from each head's own ρ_h (available in p4's E/F4 tables), as the prediction and the refutation threshold."},
 {at: "consequence", issue: "The only named prediction picks the same plan as 2K Eq. 8 (h29 gets 6 bits). The task asked which heads/widths the model chooses that Eq. 8 or GGA+PW do not; it names none, and no low-width instability for a specific head.", fix: "Under A5–A6, R_h(b)=(1-â_h²)A_h(b) is fully specified from per-head ρ_h. Solve the DP at 4.45/5.78 bits/value on CPU with data in hand and list the heads whose widths differ from Eq. 8."},
 {at: "A6", issue: "Orthogonality removes the coherent (uncentred) injection that the candidate was built on. E-0139 p1's stuck-cell correlations (Spearman −0.77 at width 2, −0.82 at width 3) indicate head-dependent correlation between E and ξ, so ε_h may vary from head to head and need not be small.", fix: "Keep the -2aE[E_prev ξ] term, or bound ε_h per head before using the margin."}]
counterexample: "none under A1–A11 as literally stated (same symbol a_h in A5 and A6). If A5's a_h is read as the state decay: put h29's gain on the 44 cuts identical in both windows (ρ29=1 for any a29), give h1 x=0.45 (k=1.45), and take a29>a1. Then G1^R/G29^R>r and m_R<0.124, or <0 when a29 is near 1, with p4 unchanged."
scope: "Theorems 1–4 and §§4.2, 7.5, 9 hold as identities and conditional bounds. The h1/h29 4↔6 prediction holds only where p4's 2K/4K gain ratio is a pure geometric horizon effect with the same decay as the error recurrence (at most the 116 cuts where both windows are complete) and E–ξ orthogonality holds at widths 4 and 6. It agrees with the 2K Eq. 8 choice for that pair; nothing about whole plans, h16, or accuracy."
open: [{assumption: "A6 (+ same a as A5)", decision_it_changes: "Whether the re-injection price is anything beyond Eq. 8 divided by a per-head lifetime, i.e. whether D1 gets a new price at all", cheapest_check: "Data in hand: E-0139 p1 prices.npz. Under A6 the per-head replay/one-step ratio equals 1-a_h². Compare layer 21 h1 vs h29 (expected ratio ≤ ≈0.23 from p4's k), noting p1 covers widths 2–3 only. Then the weighted E_prev·ξ, E², η² table for the four (head, width) pairs."},
 {assumption: "A5 (geometric form, window truncation)", decision_it_changes: "The size and sign of the predicted h1/h29 margin and any per-head lifetime correction to the DP", cheapest_check: "From p4's stored E/F4 tables: ρ_h on the 116 cuts with complete windows, and check ρ_h(4)≈ρ_h(6)≈ρ_h(G) for both heads (CPU)."},
 {assumption: "A7", decision_it_changes: "Whether 2-bit h16 is removed from the safe width menu (d_B lower bound 0.029–0.176%)", cheapest_check: "Compute q, u, c per head for all 2-bit heads in layer 22 from a non-benchmark replay (the E-0139 p1 replay path; one obligation run, not discovery)."},
 {assumption: "A10/A3", decision_it_changes: "Whether any price difference turns into an accuracy difference", cheapest_check: "Paired JSD of the fixed h1/h29 4↔6 swap on a prefix not used for selection."},
 {assumption: "A11", decision_it_changes: "none for D1", cheapest_check: "already checked in-sample (23 vs 24.65)"}]
predictive: "not ready: the threshold 0.396 is not the model's own implication (the tight bound is ≈0.70, or a point value from per-head ρ_h); the calibration uncertainty of the p4 margins (absolute margin in each half) is missing; no fact already in hand is predicted without fitting (E-0139 p1's per-head ratios could serve); and the only gap between rivals (≥0.70 vs Eq. 8's 0.124) concerns a pair where both choose the same width, so no plan-level prediction differs from Eq. 8."
```
