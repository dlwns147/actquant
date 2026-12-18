I've checked every step and recomputed the numbers. My verdict is **valid**, but it **does not change the decision**, and I found no counterexample.

**1. Steps**
- **Step 1.** The expansion is f_j(c) = ‖Z‖² − 2c·n + c²·D. Then D·c*² = ‖Z‖² − f(c*), so ‖P‖² = ‖Z‖² − L + H^eff. The D = 0 case needs p = 0, which follows from w > 0. The H^eff = Σ D(c² − c*²) correction from review 1 is now in the statement.
- **Step 2.** F and N are defined as exact differences, so the identity holds. The 2-bit ±8 term needs every move to be 1↔3 with no sign flip. That holds because r is clamped to at least 2⁻²⁴, c > 0 after the clamp, and n_j ≥ 0 since p has the sign of Z.
- **Step 3**, recomputed:
  - Row scales are 3, 2.125 and 1.9375; c⁰ = 1; initial codes are 3, 3, 1.
  - D = 2881.609375, n = 2360.072265625, c* = 0.8190119, and the binary16 rounding gives c = 0.81884765625.
  - The smallest final code input is 2.366, so all 8192 codes move 1→3 and none move back.
  - Energy per column goes from 2267.5 to 3220.8, a ratio of 1.420.
  - The half-precision rounding margin (about 10⁻⁴ relative) is well above the fp32 error bound of 8×10⁻⁶.
- **Step 4.** It telescopes correctly, and so do both weighted sandwich bounds and the J correction. As review 1 said, K and C are remainders, so this is an accounting identity with no content of its own.
- **Step 5.** Case (a) holds: if n_sat = 0, extended rounding equals finite rounding (same interior boundaries and tie rule), and with the same supplied scales and the same input, induction gives identical f and u paths. Cases (b) to (d) follow, and the clipping bias that review 1 raised is fixed.
- **Steps 7 and 8.** Adding the A3 intervals gives B⁻ ≤ B^W ≤ B⁺. The pass and forbid chains hold, including s = 0. The exact-byte DP is the standard knapsack recursion.

**2. Counterexample.** None. Theorems 1 and 2 are identities under A1–A2, and Theorem 3 only adds intervals that A3 assumes.

**3. Assumptions**
- All four are used:
  - **A1, A4:** in step 5 and the Theorem 3 DP.
  - **A2:** in steps 1–3.
  - **A3:** in step 7.
- **A1:** holds only for solo replay. E-0142 reached bitwise agreement on one solo run but only 17% agreement against the original batch.
- **A3:** unverified, and the earlier evidence is against it. STB-1's comparable intervals were about 2.8× too wide (stb1_review_3), and A3 is a deterministic hypothesis over all inputs that a single excursion would break.
- **A4:** does not hold in closed-loop deployment, because a width change in an earlier layer changes later layers' inputs.
- **Horizon (new scope point).** A pass is certified only up to T = 4096. The bench's generation cap is 16,384 (CHARTER §3b), and E-0142's divergence is measured from a 4K carried state. So the P_h sets cover only the first 4K tokens of the deployed horizon, unless A3 is rebuilt for 16K.

**4. Consequence.** "Keep Eq. 8 + DP, hold CSX-1" is consistent with the derivation, but it follows from the lack of data, not from the theorems. No cell is decided, so the decision would be the same without this derivation. Whether to deploy clean s0 or E-0146 screened A is not decided by the statement either.

**5. Value.** The decomposition is new against the sources in this folder:
- GGA Eq. 8 sums single-write costs on a reference trajectory, so it has no term for repeated quantization.
- arXiv:2610.15139 §§8,10 shows the scale-feedback inflation only empirically.
- LoReS, STEPQuant and LeapQuant treat ε_t as given.

What CSX-1 adds is the exact per-write split of energy change into −L + H^eff + F + N for this codec: refit shrinks c, then re-coding pushes inner codes out (the +8·w²r²c² terms). The step-3 example shows this can raise energy 1.42× in a single write. The knapsack DP with forbidden sets is already in E-0146, and the scale-feedback mechanism is already reported, so neither is new. The overall verdict is therefore not "known", but the new part does not yet reach the plan.

**6. Open assumptions** are ranked in the block below.

**7. Predictive readiness: not ready.** The only derived numbers come from a made-up input, plus unit conversions of E-0142's anchor. No constants are fitted, nothing is tested on held-out data, and the rival makes the same choice as CSX-1 in every cell, so there is no point where the two models give different predictions.

```proof_review
verdict: "valid"
points: [{at: "consequence", issue: "Keep Eq. 8 + DP is consistent with the derivation but rests on 0 decided cells (step 10), not on Theorems 1–3. The decision would be the same without CSX-1, and nothing chooses between clean s0 and E-0146 screened A at the same 6,998,368 B", fix: "Say the decision is unchanged for lack of data; a stability term affects the 7 MB plan only once A3 decides at least one cell differently from screened A"},
 {at: "statement", issue: "Theorem 3 certifies pass/forbid only up to T=4096. The deployed horizon is the 16,384-token cap, and the E-0142 divergence is measured from a 4K carried state, so P_h from T=4096 does not cover the deployed plan", fix: "Build A3's intervals up to 16,384, or restrict the claimed P_h to the 4K horizon and say so in the consequences"},
 {at: "A3", issue: "Every pass/forbid result depends on deterministic intervals over unobserved inputs Ω for block sums, all prefixes, V_0, C, s (and J). Earlier evidence is against it: STB-1's comparable intervals were 2.8x too wide, and a single excursion breaks it", fix: "Treat A3 as the main hypothesis, not a technical condition; the cheapest check is in open"}]
counterexample: "none (step-3 input recomputed: D=2881.609375, n=2360.072265625, c*=0.8190119, c=0.81884765625, 8192 moves 1->3 and 0 back, energy 2267.5 -> 3220.8 per column, ratio 1.420; Theorem 1 holds with signed H^eff)"
scope: "Exact per-write and cumulative energy accounting for one head of the GGA+PW-S8 codec under fixed-input solo replay (A1–A2), any width; pass/forbid and the constrained DP only where A3 intervals hold, up to T=4096, with per-head separability (A4). Excludes closed-loop free generation, the original batch runs, horizons beyond 4096, and every current 7 MB cell (0 decided)"
open: [{assumption: "A3", decision_it_changes: "Whether any head×width cell becomes pass or forbid, and so whether the 7 MB plan moves beyond Eq. 8 + DP / E-0146 screened A", cheapest_check: "The archives checked lack Z,r,c0,c,z0,z, so run one L22 h16 2-bit solo replay on non-benchmark input logging signed g by term (L,H^eff,F up/down,N,K), V_0, C, J, s; fit block and prefix intervals on early blocks and test them on later blocks"},
 {assumption: "A4", decision_it_changes: "Whether a fixed-input P_h supports a deployed equal-byte plan when the DP picks donors upstream of the restricted heads", cheapest_check: "Argument plus a CPU DP run: list the donors the constrained DP picks; a closed-loop check only if a donor sits in a layer before L19/L22"},
 {assumption: "A1", decision_it_changes: "Whether solo-replay certificates transfer to the batch serving path", cheapest_check: "Data in hand: E-0142 already shows solo bitwise match but 17% match against the batch, so keep the scope solo-only"},
 {assumption: "A2", decision_it_changes: "Whether measured L,H^eff,F,N sum to V on the real kernel, i.e. whether the decomposition can be measured at all", cheapest_check: "Run the step-3 input through the fq125/fq140 _gga code (CPU) and check c, the 8192 moves and the 1.42 ratio, then check one real write's half bit patterns against the identity"}]
predictive: "not ready: the only derived numbers are for a constructed input and unit conversions of the E-0142 anchor; no L,H^eff,F,N,K,C constants are fitted on facts; no held-out head or input is predicted; the rival (Eq. 8 + DP, E-0146 screen) makes the same choice in every stated cell, so there is no point where the two models diverge to test"
```
