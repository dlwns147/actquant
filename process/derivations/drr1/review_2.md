**Verdict: `known`.** I checked every step of rev.1 and found no gap and no counterexample. But the only thing the statement says about the decision, "keep 2K Eq. 8, with h1 at 4 bits and h29 at 6 bits on bf16 inputs", is already in `earlier/note_replayratio.md` §2 and E-0139 p4 (`facts/e139_p4.md:7`: "srp1의 replay 가격은 이 교환의 폭 결정을 바꾸지 않는다", i.e. the replay price does not change this swap's width choice). The genuinely new mathematics is Theorem 2 and the step-16 thresholds. Neither changes any head width, and the derivation now says so itself.

## 1. Steps
- **Step 2 (the review_1 gap) is closed.**
  - With m_x and M_x the actual extremes of the old values, and a ≥ 0: |m′ − a·m_x| ≤ U and |M′ − a·M_x| ≤ U.
  - That gives d₋ = aγ₋ + v₋ and d₊ = −aγ₊ + v₊, so the corrected bound adds the term a·|(1−λ)γ₋ − λγ₊|.
  - On {1,2,3} with grid {0,…,3}: γ₋ = 1, λ = 2/3, and the bound is 1/3, matching the actual |R| = 1/3.
  - The simple corollary is now applied only when both old endpoints are reached, and that premise is proved correctly for exact min–max quantization.
- **Step 4** is unchanged and holds: X_t − (AX + B) = R^G + J_P + J_N.
- **Step 5** holds:
  - R^G = s′(z′ − ŷ) + e_in + e_out, which gives |R^G| ≤ d(Z) + 2|e_in| + |e_out|.
  - The keep-code identity zδ − u − a·e_old + s′(z′ − z) + e_out checks out algebraically.
  - s′ > 0 is guaranteed by H's 2⁻²⁴ floor, and N_j ≥ 0 because z⁰ takes the sign of Z.
- **Step 7:** keeping the old code when |w + e_in| < h′/2 is correct for both the {±1,±3} and the integer codebooks. The coordinate-wise price interval follows because W is a nonnegative diagonal.
- **Steps 8, 9 and 12** hold: Cauchy–Schwarz for C = D + H, the geometric ratio, and the reverse triangle inequality.
- **Steps 13–16:** I recomputed every number and they all reproduce:
  - G and m for both prices; κ₁, F₁, f₁, R̂₂₉(6) = 9.654e−6 and the 1.75× miss; the interval [1.321e−6, 2.166e−5]; 49/961 and 8.74× / 4.98×; 38.5 / 4.49 / 13.3 / 3.19.
  - ‖z₊‖² = 2.4235916e−5 and ‖z₋‖² = 1.1285101e−5, so the square-root gap is 1.5637e−3, the per-cell ε threshold is 5.53e−4, and ρ < 0.3646.
- **Step 16's sufficient conditions are correct.** The derivation is also right to refuse the "3–4% loss shift ⇒ ρ < 0.36" argument that review_1 had floated: a total-loss difference does not bound the price of any single cell.

## 2. Counterexample
None. The {1,2,3} case is now covered, and the K3 counterexamples ([0,1,2,3] with +2.5 on one value, or both endpoints raised by 0.25) are consistent with Theorem 1.

## 3. Assumptions
- Every assumption is used: A1 in steps 2 and 8, A2 in steps 4–5, A3 in steps 1, 5 and 7, A4 in steps 8 and 10, A5 and A6 in step 12, A7 in step 14.
- **A1** is now scoped correctly: p4 ran on bf16 inputs (`facts/e139_p4.md:47`).
- **A7** is already refuted on the held-out cell, and the derivation drops it.
- **A5 and A6** are unestablished. So Theorem 3's decision clause is empty, and nothing claims otherwise.

## 4. Consequence
- "Keep Eq. 8 as the default", "no K3 knee or minimum-width rule", "no common conversion factor" and "keep state choices per head" all follow from the statement.
- Each one is a non-change, so the decision rests entirely on p4 and note_replayratio §2.

## 5. Value
- **Known (Theorem 3):** C = D + H, and cross terms vanishing under conditional centering, are LoReS Prop. 2–3 and note_replayratio §1.
- **Known (Theorem 4 and the swap):** the four-cell signed contrast is note_replayratio §2, measured in E-0139 p4.
- **New, but decision-neutral:**
  - Theorem 2. The frontier entry for LoReS notes that its "§4.1 local model ignores repeated requantization", so this re-rounding bound is not in that work.
  - The step-16 margins of 1.56e−3, 5.53e−4 and ρ = 0.3646.

```proof_review
verdict: "known"
points: [{at: "consequence 1-3", issue: "All proof steps are valid (the step-2 gap is closed by the γ term and the attained-endpoint premise), but the only decision content, keep 2K Eq. 8 and h1=4/h29=6 on bf16 L21, restates note_replayratio §2 and E-0139 p4 (facts/e139_p4.md:7). Theorem 3 restates LoReS Prop. 2-3 and note_replayratio §1. The new results (Theorem 2's code-reuse bound and step 16's sufficient margins) move no width.", fix: "Close drr1 as a codec re-rounding error account. Cite p4 and note_replayratio for the decision. Further revisions add value only if they compute the step-7 interval or the A5 ε on p4 cuts and decide a swap whose Eq. 8 sign is unresolved."}, {at: "statement (Theorem 4) / step 16", issue: "The deployed W4 path is still outside scope. ρ<0.3646 is the correct sufficient test, but no bound on ρ exists.", fix: "Re-price the four p4 cells on the W4 AWQ copy with the same cuts and weights, then check ρ<0.3646, or directly check that the W4 contrast is positive."}]
counterexample: "none"
scope: "Theorem 1: affine min-max with exact metadata (simple corollary only when both old endpoints are reached). Theorem 2: the fq125 GGA+PW-S8 low-bit branch as read (symmetric codebook, H-clamped positive factors, nearest final code), fixed-input open loop, keeping e_in, e_out, e_old, J_P, J_N, J_num; pivot and width-32 excluded. Theorem 3: any fixed linear read; the decision clause is empty while A5 and A6 are open. Theorem 4: the single L21 h1/h29 4<->6 swap, 237 cuts over 24 traces, 2K adjoint, bf16 Qwen3.5-4B inputs with arm-E weights; not W4, no other heads, no joint KV x state."
open: [{assumption: "A6 (additive state+KV prices, known remainder, common unit)", decision_it_changes: "Any KV:state byte split or conversion factor, which is the D1 deliverable itself", cheapest_check: "Data in hand: compare the summed component price contrast with the measured joint JSD contrast on existing same-budget plan pairs (E-0140 / CAK-1)"}, {assumption: "A1 scope: bf16 p4 -> W4 AWQ", decision_it_changes: "Whether h29=6 / h1=4 holds on the deployed model", cheapest_check: "Rerun p4_139.py on the W4 copy for the four cells (about 0.2 GPU-h) and test ρ<0.3646 or the sign of ΔG directly"}, {assumption: "A5 (transported surrogate error ε)", decision_it_changes: "Whether one reference pass can replace per-width replay for any undecided swap", cheapest_check: "Run the step-11 non-recursive surrogate on the retained p4 cuts for h1/h29 x 4/6 bits on CPU and compare against the per-cell ε<5.53e-4 or ε_++ε_-<1.56e-3"}, {assumption: "A2 (archived fq125 = executed code)", decision_it_changes: "Whether Theorem 2 applies to the measured path", cheapest_check: "Hash and diff _gga/_codes/_half/_fp8/_fdec and the FAST flag (CPU, minutes)"}, {assumption: "A4 (stored read vs emitted read)", decision_it_changes: "Whether p1 or p4 prices can stand in for emission JSD", cheapest_check: "Reconstruct one token's emitted read and q^T X from an existing capture"}]
predictive: "not ready: no derived price on a swap with undecided sign. The only held-out prediction (A7, R29(6)=9.654e-6) misses by 1.75x. A7 and the constant-range fresh rival both give m=0.579 because the common survival ratio cancels, so the p4 cell cannot separate them. The real-spacing fresh price Σ W h'^2/12 and the step-7 interval both need per-coordinate refit data not in the facts. A5's ε, A6's remainder and the conversion constant are all missing. Theorem 2's 0% violation rate is derived and refutable but unmeasured and off the decision."
```
