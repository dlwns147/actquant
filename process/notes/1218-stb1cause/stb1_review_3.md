**Verdict: valid.** Every step holds under A1–A4, and I could not build a counterexample. The decision it supports is "stop STB-1, no cell forbidden or certified, Eq. 8 stays as the baseline". That is the same decision review_1, review_2 and note §6 already reached. What is new is a sharper reason to stop.

## 1. Steps
- **Steps 1, 5, 6:**
  - AᵀA = a²[I − β(2−β)K] holds, so ‖A‖₂ ≤ a.
  - The error recursion E_t = A_tE_{t−1} + J_t holds, with the reference residual d^ref included.
  - The induction for the cycle prefixes holds.
  - r² = 1 + 2P + Q is exact by bilinearity.
- **Step 4:** I expanded Z and X′ term by term. The fact needed is that U_j = AP_j when U_j = a(I − βkkᵀ)P_j. With it, Z = AO + R₀V₀ᵀ and X′ − Y = J_G + J_P + J_N exactly. J_num absorbs the rest.
- **Steps 7 and 8:**
  - The sign condition is a sum of suprema over one path set.
  - The perturbation bound is the three-term expansion.
  - The safe and exceed rules hold: safe needs r₀ ≤ 10, and the non-exceeded set is propagated.
  - L⁺ is at most the sum of per-token suprema.
  - All of these are sound.
- **Step 9:** K_T uses ‖Φ‖ ≤ Πa and G_t ≤ G_T. The window where the sign can matter, 9 < K_T ≤ √99, is correct, and so is r ≥ |√Q − 1|.
- **Step 10:** I recomputed it.
  - sqrt(9 ± 2⁻¹⁴) = 3 ± 1.0×10⁻⁵ rounds to the half value 3.
  - The column scale is x/9 = 1 ± 6.8×10⁻⁶, inside the half rounding margin of 2.4×10⁻⁴, so it rounds to 1.
  - z = 3 and Q₃(9M) = 9M. kᵀM = 0 is exact, and with v = 0 every queue term is 0.
  - P = ±δ/(9 ± δ) = ±6.78×10⁻⁶.
  - The exact-sum claim assumes a tree reduction. A sequential fp32 sum gives a relative error of about 10⁻⁷, well inside the margins, so the result stands either way.
- **Step 11:**
  - The rounded values come out as stated: 5/3 → 1, 7/3 → 3, 1/3 → 1.
  - Both inputs have squared norm 932/9 and squared error 8/9.
  - The reconstructions have squared norms 100 and 108. The pair is realizable, so the review_2 gap is closed.
- **Steps 13–16:** every number checks:
  - λ = 5.62155×10⁻⁴ and 1.40539×10⁻⁴.
  - The width ratios 3.91 … 11.0.
  - B_neg and K_T/√99 (136.8 … 48.7).
  - The B_T values are consistent with α, s_min and J_max. For example, h29 at 4 bits gives J_max ≈ 485·4.71/3924 ≈ 0.58.
  - η = 0.3782 and 0.503; 290.5; 1 − 0.05^{1/24} = 0.1173.
- **Step 14 is sound only for the feature abstraction.** The abstraction has no constraints between regions, so the upper end is at least log r₀ + T·max_r m_ax,r, which is above log 10. The observed path R ≤ 1.45 rules out a universal exceed. So within that abstraction, U is proved, not just fitted.

## 2. Counterexample
None. Theorem 1 only promises a certificate. Theorems 2 and 3 are existence claims, proved by steps 10 and 9.

## 3. Assumptions
- **A1** holds by construction for E-0143: the inputs are captured and replayed through the same kernel, and the kernel matches the fp64 reference to within 1.8e-5.
- **A2:** E-0143 §4(b) confirms the derivation is right not to assume homogeneity or endpoint preservation.
  - Step 2's formula, ρ = sqrt(m/ω), is not checked against fq125 in this folder.
  - Step 10 uses ω = 1, so any sqrt(m) normalisation gives the same result there.
- **A3** is used in steps 8 and 13.
- **A4** holds on the observed path (s_min = 4.67 / 4.71).
- **A5** is used only in the conditional step 16.
- **Scope of Theorem 2:** the sign flip comes only from the prefill error E₀, with J ≡ 0 throughout. It shows nothing about the injection terms ⟨L_i, J_{n+i}⟩. Theorem 3 makes the sign irrelevant at K_T ≥ 485, so this does not change the decision.

## 4. Consequence
"Stop" follows only for the scalar bound K_T, which assumes ‖A_t‖₂ ≤ a_t.
- With α ≈ 1, that bound gives G_T ≈ T. It ignores the contraction from the erase term β(2−β)‖kᵀX‖² that step 1 itself derives.
- The real error on the path is tiny: R_T is 1.23–1.45. The 49–137× gap is therefore looseness in the bound, not real error.
- A bound on the product of transitions over a window, using how fully the keys span the space, would give G ≈ w/(1−ρ_w) instead of T. That could bring K_T into the range ≤ √99, the safe condition under the step-9 sign assumption.
- The derivation lists "a new direction constraint" as a reason to reopen, but it does not show this one fails.

The other consequences follow as scoped:
- 0 cells forbidden.
- Eq. 8 stays as a default, not as a proven optimum.
- The E-0140 blow-ups are a separate empirical decision.

## 5. Value
- Theorem 1 is abstract interpretation (Cousot & Cousot 1977) applied with LoReS Prop. 2.
- Theorem 3 is Cauchy–Schwarz.
- The decision matches review_1 and review_2.
- New and relevant to the decision: sign information alone cannot change a cell unless 9 < K_T ≤ √99, and E-0143's fitted K_T is at least 485. The feature-region abstraction is also shown unable to certify.

That is a valid, limited negative result, not just a restatement.

```proof_review
verdict: "valid"
points: [{at: "consequence (stop)", issue: "The stop rests on K_T built with ||A_t||_2 <= a_t; at alpha ~ 0.99999 this makes G_T ~ T and ignores the erase contraction beta(2-beta)||k^T X||^2 from step 1. Observed R_T is 1.23-1.45, so the 49-137x gap measures looseness of this bound, not real error. A windowed transition-product bound could put K_T in the range <= sqrt(99), the safe condition under the step-9 sign assumption, and decide cells.", fix: "Before declaring the path stopped, bound the windowed product norm ||A_{t+w}...A_{t+1}||_2 <= rho_w on the captured L21 h1/h29 inputs and recompute K_T with G ~ w/(1-rho_w). Stop only if K_T stays above sqrt(99)."}, {at: "statement (Theorem 2)", issue: "The realizable sign flip comes only from the prefill error E_0, with J = 0 throughout. It says nothing about whether the injection projections <L_i, J_{n+i}> have a fixed sign under GGA+PW.", fix: "Restrict Theorem 2 to the B_j term, or build a pair with J != 0. Theorem 3 makes this irrelevant to the decision at K_T >= 485."}, {at: "step 14", issue: "'STB-1 = U' is proved only for the feature-region abstraction without transitions between regions and for U_phys. Abstractions with key-span or transition constraints are not covered.", fix: "State this scope in the decision proposition (it is partly stated already in does_not_imply)."}]
counterexample: "none"
scope: "Fixed-input open-loop replay (E-0143, W4 AWQ) of the non-held-out L21 h1/h29 at widths 2/3/4, T=4096, with the codec as implemented. Under the scalar bound K_T (with ||A|| <= a) and the feature-region abstraction, sign information cannot change any cell and 0/6 cells separate STB-1 from the rival. The 16384 extrapolation and the 12 held-out cells are untested. Closed loop (E-0140, E-0142) is outside."
open: [{assumption: "Q bound = scalar K_T with ||A_t|| <= a_t (implicit in steps 9 and 14)", decision_it_changes: "Stop vs continue STB-1: whether any cell can reach K_T <= sqrt(99)", cheapest_check: "Data in hand after regenerating the captures (run143.sh 1, CPU is enough): compute rho_w = ||Phi_{t+w,t}||_2 over windows w = 64-512 for L21 h1/h29 and recompute K_T."}, {assumption: "A3 (a prior input set tighter than U_phys, with transition constraints between regions)", decision_it_changes: "Whether any (head, width) cell can be certified or forbidden", cheapest_check: "Argument first: which key-direction constraint is justified before generation; then a block-interval recomputation using region transition counts from rec_4096.npz."}, {assumption: "A2 (step 2 formula = fq125 kernel)", decision_it_changes: "Only the step-10 construction, and only for omega != 1", cheapest_check: "Read fq125.py _gga and check rho = sqrt(m/omega) and the column recomputation."}, {assumption: "A5", decision_it_changes: "Only the joint probability price, which is unused while no safe set exists", cheapest_check: "None needed until a certified joint safe set C_pi exists."}]
predictive: "not ready: every derived cell is U under both STB-1 and the rival (0/6 measured, 0/6 extrapolated), so the models never separate. No held-out fact is predicted (the 12 held-out cells are left untested, and the task's obligation to name the crossing cells is not met). The derived numbers are thresholds, the 49-137x tightening factors, and two toy constructions. The rival's constants (alpha, J_max, s_min) are fitted on the same path rather than set before generation."
```
