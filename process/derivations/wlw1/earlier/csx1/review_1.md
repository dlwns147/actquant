I checked the algebra of every step and recomputed the step-3 numbers myself: D^c = 2881.609375, N ≈ 2360.07 (the text says ≈2360.3, which is still inside its interval), c* ≈ 0.81901, half-rounded c ≈ 0.81885, input energy 2267.5 per column, reconstruction energy about 3221 per column, ratio about 1.42. My verdict is **gap**. The statement block as written is false, and the proof's own step 1 shows why. With that one edit applied, I found no counterexample.

## 1. Steps
- **Statement vs. proof step 1.** Theorems 1 and 2 are written with H_t = Σ D_j^c(c_j−c_j*)². Expanding ‖c_j p_j‖² leaves a linear cross term I_t = 2Σ D_j^c c_j*(c_j−c_j*), so the correct identity uses H^eff = Σ D_j^c(c_j²−c_j*²). The proof says to read H as H^eff in Theorems 1–3, but the statement block still has H_t.
  - It fails on the derivation's own step-3 input. With c = H(c*) ≈ 0.818847 and c* ≈ 0.819012, each column has I ≈ 2·2881.6·0.819·(−1.65×10⁻⁴) ≈ −0.78, about −100 over 128 columns. H_t is about 0.01.
  - If c > c*, the as-written form underestimates growth, which can produce a false "pass" in Theorem 3. The proof says this itself.
  - **Fix:** write H^eff in the statement of Theorems 1–3.
- **Steps 2, 4, 7, 8.** These follow. B^W = ‖X‖_W² is a telescoping sum because K and C are defined as remainders, so it is an exact accounting identity with no content of its own. The two weighted bounds, the J correction, the interval check and the exact-byte DP are all correct.
- **Step 3.** All codes, scales and bounds check out.
- **Step 5 (the scale intervention).** The causal claim is stated as "the effect of this intervention", which is correct. As a test, though, it is biased.
  - Path f takes r and c from the reference state. With a bounded codebook, the stored part then satisfies |O_ij| ≤ q_b·r_ij^ref·c_j^ref. That holds the stored part to roughly the reference's size, whatever caused the growth.
  - So "f stays below τ" is close to built in. Saturation, not scale feedback, can explain it, and obligation 3 cannot really fail.
  - **Fix:** log saturation counts on path f, and add a control that does not clip, for example frozen dynamic scales or a widened codebook.
- **Assumption A3 vs. step 7.** Step 7 needs an interval for every prefix within a block and an interval [s⁻, s⁺] for the reference energy on paths not yet observed. A3 as written covers only block totals and the queue correction. Both missing intervals should be added to A3.

## 2. Counterexample
Only against the statement as written: the step-3 input above. I found none against the H^eff form.

## 3. Assumptions
- **A1:** The E-0142 report shows bitwise replay only for a solo run. Against the original 480-row batch, only 17% of units match over 64 tokens. So the result holds for solo, fixed-input replay only.
- **A4:** Separability holds by construction under fixed per-head inputs, as in the E-0139 replay. It does not hold for the 7 MB plan as deployed. A donor at L0 h0 changes the inputs to every later layer, including L22.
- **A3:** Unshown. The analogous ex-ante intervals in STB-1 were 2.8× too wide (stb1_review_3).
- **A5 and A6:** Neither is used by any theorem.
  - A6 is already decided by the anchor fact in task.md (h16 at 3,824×), so it is not a held-out test.
  - A5 relies on value heads 2j and 2j+1 sharing a key head, which needs the repeat_interleave mapping rather than a tiled one. That is unverified here.

## 4. Consequence
"Keep Eq. 8 + DP" follows, but it would hold without this derivation. The proposed L22 h16 ↔ L0 h0 swap does not follow from Theorem 3. Under that theorem the constrained DP chooses the donor. With {2,3} forbidden for the four flagged heads, that DP is E-0146 screened A, which has already been run. The swap's layer-0 donor is also the choice that most breaks A4 in closed loop.

## 5. Value
- **Theorem 3** is a standard knapsack DP with a feasibility constraint, which E-0146 already implements using flag-based forbidden sets. It is known.
- **The scale-feedback mechanism** was already shown in arXiv:2610.15139 §§8,10.
- **Theorem 4** follows trivially from the setup.
- **What is new:** Theorem 1 with H^eff and the 2-bit ±8 r²c² recoding term, plus the step-3 construction. None of these changes the plan until measured.

```proof_review
verdict: "gap"
points: [{at: "statement", issue: "Theorems 1–3 are stated with H_t=ΣD(c−c*)²; the true identity needs H^eff=ΣD(c²−c*²). The literal form is off by I_t=2ΣD c*(c−c*) (≈−100 on the step-3 input) and can give a false 'pass' when c>c*", fix: "Replace H_t with H^eff in the statement of Theorems 1, 2 and 3 (the proof already does this)"},
 {at: "A3", issue: "Step 7 needs intervals for every prefix within a block and for the reference energy ‖S_t‖² ∈ [s⁻,s⁺] on unobserved paths; A3 covers only block totals and the queue correction", fix: "Add both intervals to A3's statement and check"},
 {at: "step 5", issue: "Path f uses reference r,c, so a bounded codebook caps |O_ij| ≤ q_b r^ref c^ref. Non-divergence of f is close to built in by saturation, so the check cannot separate scale feedback from any growth the codebook clips", fix: "Log saturation counts on f and add a non-clipping control (frozen dynamic scales or a widened codebook); only a divergence that f removes without saturating counts as scale feedback"},
 {at: "consequence", issue: "The L22 h16 2→4 / L0 h0 4→2 swap is not derived. Theorem 3 gives the constrained DP, which with {2,3} forbidden for the four heads is E-0146 screened A (already run). A layer-0 donor also breaks A4 in closed loop because it changes L22's inputs", fix: "State the candidate as the constrained DP over the P_h sets; any 2-head swap must use a donor whose change does not alter L22's inputs, or be checked in closed loop"},
 {at: "A1", issue: "E-0142 shows bitwise replay only for a solo run; against the original batch run only 17% of units match over 64 tokens", fix: "Limit every fixed-input claim to solo replay"}]
counterexample: "Against the statement as written: the step-3 input (unit weights; rows 9, 63×4.515625, 64×3.75390625). Here c*≈0.819012 and c=H(c*)≈0.818847, so V−‖Z‖² differs from −L+H+F+N by I≈−100. None against the H^eff form."
scope: "Exact accounting for one head under fixed-input solo replay of the implemented GGA+PW-S8 codec (A1–A2), for any width; the exchange rule holds where A3 intervals and A4 separability hold. That excludes closed-loop free generation (E-0140, E-0142) and the original batch runs. No cell is decided on the current records (Theorem 4)."
open: [{assumption: "A3", decision_it_changes: "Whether any head×width cell becomes pass or forbid, i.e. whether the constraint can move the 7 MB plan beyond Eq. 8 or E-0146", cheapest_check: "Check whether E-0139/E-0143 dumps hold Z,r,c0,c,z0,z. If not, run a minimal replay of L22 h16 at 2 bits on non-benchmark input: fit block-sum and prefix intervals of g on early blocks, test on later blocks"},
 {assumption: "A4", decision_it_changes: "Whether a fixed-input certificate supports a deployed equal-byte swap (especially with a donor upstream of L22)", cheapest_check: "Argument plus a CPU re-run of the constrained DP to list the chosen donors; check closed loop only if a donor sits upstream of L22"},
 {assumption: "A1", decision_it_changes: "Whether per-head replay results transfer to the batch serving path", cheapest_check: "Data in hand: E-0142 already shows only solo replay matches; restrict scope to solo"},
 {assumption: "A2", decision_it_changes: "Whether the measured L,H^eff,F,N add up to V on the real kernel", cheapest_check: "Compare stored GGA factors and half bit patterns from one existing dump against the identity"},
 {assumption: "A5", decision_it_changes: "Only the exploratory pair prediction", cheapest_check: "Read cap139.py's key→value head mapping (repeat_interleave vs tile)"},
 {assumption: "A6", decision_it_changes: "Only the exploratory E-0139→E-0142 transfer; h16 is already the anchor fact", cheapest_check: "Separate h17's own above-10 rate in E-0142 ana.json/units.json if per-head values were saved"}]
predictive: "not ready: Theorems 1–3 give no numerical prediction on the facts; the only derived number is the made-up step-3 input. The A5 split was defined after seeing the data, and A6 is the task's anchor fact, so neither is held out. No L,H^eff,F,N,K,C constants have been fitted. The rival (Eq. 8 + DP / E-0146 screen) chooses the same as CSX-1 in every cell stated, so no point where they diverge can be tested yet."
```
