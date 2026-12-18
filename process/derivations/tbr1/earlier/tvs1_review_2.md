I've checked every step of the revised derivation. The mathematics holds and the decision follows, so the verdict stays `valid`. The two scope points below, on A4 and on Theorem 4, do not change the decision.

**1. Steps.** I recomputed each step and found no gap.
- **Step 1:** the telescoping argument and the value identity are correct; prefixes come from P and suffixes from Q.
- **Steps 3–4:** C = Σ_k min(P_k, N_k) and the Möbius inversion are correct. The random-sign example (now with a ≤ 1/4), the top-1 support flip and the projection value −0.1 are correct.
- **Step 5:** the bound |K_X − K_Y| ≤ L_A(X) + L_A(Y) + E d(r_X) + E d(r_Y) can never be below |g|. That correctly retires certification from isolated prices.
- **Step 6:** the softmax first-order TV and second-order squared coefficients are correct.
- **Step 7:**
  - m_B = 3k·m_A² and both Lagrange gaps are correct.
  - The common-R reversal is correct: A gains 0.10 vs 0.12, E gains 0.14 vs 0.0672.
  - m_E = k(1+r)/(1−r)·m_A² under a common shrink rate r is correct.
  - The tail example (0.020/0.010 vs 0.0024/0.0060) and π/2 for the Gaussian are correct.
- **Step 8:** a = πm + (1−π)n, β_eff = γ+ν, the 0.1358 slope, the 2δ_u bound on the approximately flat model and 1 − 2^{−β} are correct.
- **Step 9:** φ″(0) = 2f(0), the 3× floor giving [2/3, 4/3], and the sigmoid stop formula are correct.
- **Step 10:** I recomputed every number: 5.54/7.83/0.89σ; q = 0.0798611 and 112.59; 44.11, 241.28, 0.1223, 1.04 SE, 0.23 SE, and both normal intervals.
- **Step 11:** TV of (0.2, 0.4, 0.4) vs (0.2, 0.8, 0) is 0.4, as claimed.
- **Step 12:**
  - θ = −2 is correct.
  - The Bonferroni critical value 2.576 gives an SE of 1.165, a 1.614 SE at 600 items and a half-width of 4.16. About 1,153–1,154 items would be needed.
  - The GPU-h arithmetic and the bits/value figures (4.4505 and 4.6667) are correct.

**2. Counterexample.** I found none. Theorems 1–3 are identities or triangle inequalities. Theorems 4–5 are existence claims or sufficient conditions, and each is backed by a construction I checked. Theorem 6 is a non-identification claim, shown by building distributions consistent with the stored statistics.

**3. Assumptions.**
- **A4 is false on the measured path.** E-0145 says zero injection gives dL = 0 exactly and repeated runs are bit-equal. So the run-to-run noise is a point mass at 0, not a continuous symmetric density.
  - The β = 2 noise-floor branch therefore has no domain there. φ(e) − φ(0) = |e| exactly, so the gate's "squared collapse below the floor" cannot occur.
  - On the BF16 path, the |dL| of 0.3–3 from rounding alone is a deterministic branch. It belongs in the branch event D_u of step 8, not in A4.
- **Theorem 4 needs a narrower scope.** The greedy and equal-plan result for A, B and E needs the feasible set to be a uniform-cost budget (or a polymatroid). The "existing divergence constraints" and the PW/pivot byte costs are not shown to be of that form. Step 7's last paragraph already says to optimize directly otherwise, but consequence 2 states the identity without that condition.
- A3 and A7 are now correctly confined to K3-off heads, or heads whose outputs reach no later K3 write. A5 is used only for Theorem 5. A6 is used only for the transfer in step 5. A1 and A2 are used throughout and are stated with their limits.

**4. Consequence.** "Eq. 8 stays, 0 widths changed" follows from Theorem 6 plus the burden-of-proof rule shared with k3b1(iii) and drr1. It does not follow from a proof that the derived term is zero. The derivation says so in consequence 10, and its status split is correct: first-order TV is closed on the deployed path, and finite TV remains a separate open question.

**5. Value.** These results are not in k3b1, drr1, or 2607.19510 / 2609.07664:
- κ = kα² gives the same plans as Eq. 8. This refutes the gate's "doubled spread / high-entropy" mechanism.
- A common e/a² ratio alone is not enough for A and E to pick the same plan, but adding a common shrink rate r is enough.
- On fully flat branch-dominated heads, every width promotion gains nothing.

These change the test design, not the decision.

**6. Cheapest open check.** E-0145's saved p1 rows already hold dL per window, head *and width*. On CPU, the mean |dL| at width 2 vs width 3 per head is a proxy for A5 flatness. The per-head ratio E[dL²]/(E|dL|)² and the 3-to-2 shrink ratio are proxies for A7. The derivation declined to compute these only because its packet lacked the rows.

```proof_review
verdict: "valid"
points: [{at: "A4", issue: "E-0145 records zero injection giving dL=0 exactly and bit-equal repeats: the run-to-run noise is a point mass at 0, so A4's continuous symmetric density is false on the fp32 harness; there φ(e)−φ(0)=|e| exactly and the β=2 noise-floor branch (and the gate's 'squared collapse below the floor') has no domain. The BF16 |dL| 0.3–3 is a deterministic rounding branch, i.e. part of D_u in step 8, not A4 noise.", fix: "Scope A4 to stochastic-kernel runs only; drop the '≥3× floor on 12/16 heads' gate for the deterministic fp32 path (floor is 0 there); put BF16 rounding into the branch event D_u."}, {at: "statement (Theorem 4) / consequence 2", issue: "That A and B pick the same plan when κ=kα² (and the common-R plus common-r result for A and E) is proved by greedy over equal-cost promotions with diminishing gains. That is optimal only when the feasible set is a uniform-cost budget (or polymatroid); the existing divergence constraints and the PW/pivot/metadata byte costs are not shown to be of that form.", fix: "State in consequence 2 that the identity holds only when every compared promotion has the same byte cost and the extra constraints are per-head bounds; otherwise solve both objectives on the real F, as step 7's last paragraph already says."}]
counterexample: "none (Theorems 1–3 are identities or triangle inequalities; Theorem 4's inversion and sufficiency claims, Theorem 5's flat-model neutrality and Theorem 6's non-identification are backed by constructions I recomputed)"
scope: "Theorems 1–3 and 5–6 hold under A1–A2 for any common prefix law (A6 only for μ_cal→μ_R transfer of a measured G). Theorem 4 and A7 hold only on K3-off heads or heads not upstream of a later K3 write, with uniform promotion costs. The noise-floor (β=2) branch has no domain on the deterministic fp32 path. On the deployed K3 path only the finite branch model of step 8 applies, and the records do not identify its width dependence."
open: [{assumption: "A5 (width-flatness of the branch-dominated response on K3-upstream heads)", decision_it_changes: "whether finite TV can change any feasible exchange at all (finite-TV candidate closes vs stays PARK)", cheapest_check: "data in hand: E-0145 p1 rows (win,t,layer,head,width,dL) on CPU — paired mean |dL| at width 2 vs 3 per head with bootstrap CI as a flatness proxy; then the 16-head sampler-TV table with payload hashes"}, {assumption: "A7 / common R_u=e_u/a_u² and common shrink rate r", decision_it_changes: "whether A and E pick the same plan (if so the objective swap has no allocation effect)", cheapest_check: "same E-0145 rows: per-head E[dL²]/(E|dL|)² and mean|dL|(3)/mean|dL|(2); then exact a, e on the 16-head table"}, {assumption: "A3 (smooth region)", decision_it_changes: "which heads, if any, the first-order explanation and Theorem 4 cover", cheapest_check: "argument: list from the layer schedule the heads whose outputs reach no later K3 write"}, {assumption: "A6", decision_it_changes: "transfer of a measured joint G from calibration windows to 16K generation", cheapest_check: "joint replay on prefixes stratified by length and think-end proximity"}, {assumption: "A2", decision_it_changes: "equal-byte feasibility and whether the prompt-chunk raw-bf16 read semantics match", cheapest_check: "DB7 byte counter plus one request's prompt/decode boundary comparison"}, {assumption: "A1", decision_it_changes: "applicability of Theorem 1 and the value identity", cheapest_check: "sampler mask, probability sum, stop and cap check on one request"}, {assumption: "A4", decision_it_changes: "only the noise-floor branch; already false on the fp32 path", cheapest_check: "data in hand: E-0145 bit-equal repeats; for any stochastic-kernel path, repeat runs to get the zero mass"}]
predictive: "not ready: no post-sampler TV quantity has been measured, so no constant is fitted on TV and no held-out TV fact is predicted. The step-10 checks are post-hoc splits of the same reports. β=0 vs 1 vs 2 (relative gain 0/50/75%) are conditional model outputs with no measured interval. The rival's (Eq. 8 / E) numbers for the same quantity cannot be compared with any data until the 16-head paired-injection table exists."
```
