I've checked the stb1 proof line by line. **Verdict: valid.** Every step holds under A1–A4, and I could not build a counterexample. It does not yet support the decision, though: it marks all 12 cells undecided, and its one named prediction for those cells is a judgment call that the records may already contradict.

## 1. Steps
- **Step 1:** holds. With K=kkᵀ a projection, AᵀA = a²[I − β(2−β)K], so ‖AX‖² and m² come out as stated, and ‖A‖₂ ≤ a when 0 ≤ β ≤ 2.
- **Step 2:** holds. ℓ = log(r′/r) exactly. The growth conditions c > −u/2 and c > [(m_ref/m)² − 1 − u²]/(2u) are both right.
- **Step 5:** the bounds are sound. V = (u+c)² + 1 − c² is never negative, it rises with c, and it is convex in u, so the formulas for v₊ and v₋ are right. |q| ≤ ad follows from Cauchy–Schwarz and ‖A‖₂ ≤ a.
- **Steps 6–8:** the induction and the telescoping sums are sound. The "never exceeds" and "always exceeds at one common time" conditions only ever take maxima or minima over supersets, so both are correct. Theorem 2 is plain telescoping.
- **Step 9:** I recomputed the example. lᵀx = −4/5, ‖l‖² = 148/25 and Ax = x + (2/25)l. The 2-bit grid is {±0.36, ±1.08}, and 0.888 lies 0.192 from the end point 1.08, so it rounds to 1.08. The 3-bit grid has a level at 0.7714, so 0.888 rounds there. The 3-bit result is orthogonal to l, and the ratio stays near 0.951. Min–max rounding scales with the state, so X_t = 1.08ᵗx for any gate a. 1.08³⁰ = 10.06.
- **Steps 11–13:** these hold. I rechecked η ≈ 0.124 for n = 201, δ = 0.05, m = 12, and the bound |A∩B| ≥ 200 + 198 − 201 = 197.
- **Theorem 3, "squared error alone" part (minor):** step 10's pair J = ±uY cannot be produced by a min–max codec that keeps the end points. Step 9's two cases also have different squared errors (one is zero). So this part is shown only for an arbitrary codec. It does not change the result.

## 2. Counterexample
None. Theorem 1 is sound because it only promises a certificate, which may be "undecided".

## 3. Assumptions (scope)
- **A1 (same inputs on both paths)** holds by construction for the open-loop, fixed-input replay in E-0139 p1/p3: keys are l2-normalised, β is a sigmoid, a = exp(g).
- **It does not hold for E-0142.** There the fp32 rebuild changes upstream layers, so layer 22's inputs differ between the two paths.
- **E-0140 is probably the same:** it scores whole plans, so each layer's inputs likely differ from the reference. This is not certain.
- So the 197/201 check and the "3.58× the 10× threshold" growth-rate figure do not test the model. They only compare the reported facts with each other.
- **A2/A3:** Theorem 1 always holds, but whether it ever settles a cell depends on how tight U_h is. If the key direction can be anywhere on the sphere, a 2-bit dynamic grid almost certainly gives ℓ⁺ > 0 and ℓ⁻ < 0 at every step, so every cell stays undecided.

## 4. Consequence
The allocation rule (set certified cells to zero, keep Eq. 8 for safe cells) follows. But no cell is certified, so the decision does not change. This is the same result as `earlier/note_replayratio.md` §6.

The registered hypothesis that width 3 never blows up, (2,3,4) = (1,0,0), is open to challenge from data already in hand:
- E-0140 p1 reports that under plan R "the same heads" go above 1e16 at 2–3 bits on the max-|entry| measure.
- Since ‖X‖_F ≥ max|X| and ‖S‖_F ≤ 128·max|S|, the Frobenius ratio is then at least 1e16/128, far above 10.
- E-0139 p3 also has all four heads above a read-price ratio of 1 at width 3.

Whether ban only width 2 or widths 2 and 3 for these heads depends on this.

## 5. Value
- Theorem 1 is the standard interval / abstract-interpretation reachability method (Cousot & Cousot 1977).
- Theorem 2 is telescoping, step 11 is LoReS Prop. 2, and step 13 is Hoeffding.
- What is new is step 9: an explicit case where the transition never expands, yet the endpoint-preserving dynamic grid causes exponential relative growth at 2 bits and none at 3. This explains the scale feedback that arXiv:2610.15139 observed. It does not yet bear on any cell.

```proof_review
verdict: "valid"
points: [{at: "consequence", issue: "All 12 cells are undecided, so no forbid/price decision follows. The only cell-level output, (2,3,4)=(1,0,0) per head, is judgment, and its width-3 '0' looks contradicted by data in hand: E-0140 p1 says the same heads exceed 1e16 at 2–3 bits on max|entry| (Frobenius ratio >= 1e16/128 >> 10), and E-0139 p3 has all four heads above read ratio 1 at width 3.", fix: "Check from E-0140 results/state_blowup.json whether those heads are (19,14),(19,15),(22,16),(22,17). If so, register width 3 as 1 (or undecided) before any new trace, and make the allocation constraint cover widths 2 and 3."}, {at: "A1", issue: "E-0142 (and probably E-0140) compare against an fp32 rebuild whose upstream layers differ, so a_t, k_t, v_t are not shared. The 197/201 check and the 3.58x-threshold rate are outside the theorem's scope and test nothing in it.", fix: "Label them closed-loop facts. Use E-0139 p1/p3 open-loop replay as the only in-scope held-out set, or add a closed-loop model of upstream input change."}, {at: "statement (Theorem 3)", issue: "The 'squared error alone cannot decide' clause rests on step 10's J=±uY, which an endpoint-preserving min–max codec cannot produce. Step 9's two cases also have different squared errors.", fix: "Give a pair realizable by one codec with equal ||J|| and opposite sign of log f, or restrict the clause to an arbitrary codec."}, {at: "step 5 / A3", issue: "Sound, but with a full-sphere key set a 2-bit dynamic grid makes every interval straddle zero, so the method may decide nothing. This is untested.", fix: "Show on one non-held-out head that the region intervals on [ℓ-, ℓ+] can be narrower than log(10)/4096 per step."}]
counterexample: "none"
scope: "Open-loop, fixed-input replay of one head (E-0139 p1/p3 setting), A1 structurally true (unit keys, sigmoid β, a in (0,1]), codec as implemented (A2), inputs inside U_h. Finite-T certificates only; infinite time needs A5; closed-loop deployment (E-0142, likely E-0140) is outside."
open: [{assumption: "A3 (U_h, Z_0 tight enough to resolve)", decision_it_changes: "Whether any (head, width) cell can be forbidden or priced at all, versus keeping Eq. 8 everywhere", cheapest_check: "Replay one trace on CPU (Triton interpreter) or GPU 3/6 for a few non-held-out heads at widths 2/3. Log per-token m, m_ref, u, c and the exact ℓ_t, and compare the spread of per-region ℓ bounds with λ* = 5.6e-4."}, {assumption: "A2 (the GGA+PW scale rule is endpoint-preserving and scales with the state, as in step 9)", decision_it_changes: "Whether the step-9 feedback mechanism applies to the real codec, and so whether low width is a structural risk", cheapest_check: "Argument from the codec source: check that Q(αY)=αQ(Y) and that group max/min map to grid end points, including the FP8 queue flush."}, {assumption: "A1 (inputs shared, open loop)", decision_it_changes: "Whether fixed-input certificates can screen deployment (closed-loop) plans", cheapest_check: "Data in hand: compare the E-0139 p3 divergent heads with E-0140 state_blowup.json heads per plan and width."}, {assumption: "A6", decision_it_changes: "Only the probabilistic price p+_{hw}, not the set certificate", cheapest_check: "Trace-split the existing 24 p76 traces: exceedance per head and width in each half."}, {assumption: "A5", decision_it_changes: "Only claims beyond T=4096 or 16384; not the allocation at a fixed cap", cheapest_check: "Argument: set inclusion of the normalized-scale/phase region after one queue cycle, only for cells already certified."}, {assumption: "A4", decision_it_changes: "None in practice (zero states give infinite bounds, which are safe)", cheapest_check: "Log the minimum ||S_t|| in the same replay."}]
predictive: "not ready: no cell-level prediction is derived (all 12 undecided; (1,0,0) is judgment and may already conflict with E-0140 at width 3). No ℓ± constants are fitted on non-held-out heads, so nothing is predicted for the four held-out heads. The derived numbers are only a threshold (λ* = log10/4096), a toy example and consistency checks on closed-loop facts. The rival's J_max/(1−α)/s_min is not computed, so where the two models split on the 12 cells is not stated."
```
