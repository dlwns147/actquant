I've read every file in the folder and checked each step by hand. The proof holds, but its own Eq. 7 decides the task against the saturating cost.

## Lead point: Eq. 7 already settles the decision

**The fixed-decoder cost is exactly the linearization D.** Use B₀ = KV⁻¹ and W = (S − KV⁻¹Kᵀ)⁻¹. By Woodbury, N⁻¹ = V⁻¹ + V⁻¹KᵀWKV⁻¹, so B₀ᵀWB₀ = N⁻¹ − V⁻¹ = G.

- Under A3 the cross term in (7) is zero, so a decoder fixed at its clean optimum has L_d(P) = ½ tr(GR_P) = D(R_P). This holds at every error size, not only for small errors.
- Saturation, the concavity in step 4 and the reversal in step 6 therefore exist only for a decoder that is refitted to each plan's noisy read. The gap D − L is exactly the KL term K_d(P) − K_d(0) from step 5.
- The derivation says saturation "can disappear". In fact it always does for this decoder.
- In the step-6 witness, the fixed decoder scores A at 1 and B at 0.75, so it agrees with D and with Eq. 8. There is no reversal.

The deployed network is a fixed decoder. So for the deployment question the cost reduces to a forward-weighted readout MSE with weight G. That is task option (b), "it reduces to a weighted C_w", proved by the derivation's own equations.

## 1. Steps
Every step follows:
- **Eq. 1–2:** the Gaussian conditional, and invariance under affine maps on either side.
- **Eq. 3:** the derivative of (1).
- **Eq. 4:** under A3, V and N both shift by R.
- **Step 4:**
  - The first derivative is ≥ 0, because N ⪯ V reverses on inversion.
  - The second derivative is −½ tr(A² − A′²) ≤ 0, via the trace of (A − A′)(A + A′).
  - The bound b(R) uses inverse order, and the pair bounds ΔD − b_A ≤ ΔL ≤ ΔD + b_B are correct.
  - The singular-B limit leaves det V_nn / det N_nn.
- **Step 5:** the decoder identity is cross-entropy = H + KL. The y² example gives 3[(v+r)² − v²].
- **Eq. 8:** checked.
- **Witness:** I recomputed ½ log(5/6) = −0.0912, ΔD = 0.25 and F_C(1) − F_C(0.75) = 0.4692 − 0.4022 = 0.067. The second comparison gives ½ log 0.8 = −0.1116.

## 2. Counterexample
I found none. The reversals are conditional existence claims, and their hypotheses (byte equality, Eq. 8's order, scalar isolation) are stated openly.

## 3. Assumptions
- **A3 fails in the regime the result needs.** Saturation only matters when b(R) is large against the pair margin, which means 2–3-bit cells. There, a deterministic affine-group rounding with clipping gives error that depends on the signal (shrinkage, like E = −aY), so Cov(Y, E) ≠ 0. Step 2 itself shows the additive formula then charges loss where the true loss is 0. E-0139 (replay prices 130–270× below independent-injection prices) also shows the errors are not independent injections.
  - What's left: the small-error regime, where L ≈ D and nothing reverses.
- **A missing assumption:** that recall of the token-rule target is linked to the cap-hit failures that make up the verdict gap (E-0153: 312 of 319 pairs). Nothing states or supports it.
- **A4:** heads are summed through the projection, so "independent output coordinates" needs pre-projection coordinates. The witness is hypothetical.

## 4. Consequences
Task item 1 also asks which orders are invariant to the target convention, and "no general order is invariant" leaves that unanswered. Under A3 the answer is: exactly the pairs where one error covariance dominates the other (Loewner order, R_A ⪰ R_B).
- On those pairs every PSD-weighted MSE already agrees, because L is monotone along PSD directions for any target.
- For any other pair, a scalar target with loading k ranks the plans by k(N + R)⁻¹kᵀ. Since (N + R_A)⁻¹ and (N + R_B)⁻¹ can't be ordered, some k gives each order.

So every reversal the statement can produce depends on the chosen convention. Taken with step 1 (no identifiable target) and the lead point (fixed decoder = D), the statement supports (b), stop the line. The deciding test's capture is not supported.

## 5. Value and feasibility
- The log-det identity, its invariances, concavity in noise covariance and the mismatched-decoder identity are all standard (Chechik et al.; Ganti, Lapidoth and Telatar).
- The small-error limit is a weighted readout MSE, which the derivation concedes (Claude's objection 4).
- New: the pair certificate (6) and the matched-control witness, which are elementary.
- Feasibility answers:
  - The nearest-result answer leaves out the closest method for the fixed-decoder case: a forward-weighted readout MSE, i.e. the observability-Gramian rival.
  - The C_w spans 2.22, 1.07 and 4.58 are correct.
  - The decision needs the target-to-accuracy link, which can't be observed, so the forecast is not ready.

```proof_review
verdict: "valid"
points: [{at: "step 5 / statement", issue: "By Woodbury, B0ᵀWB0 = N⁻¹−V⁻¹ = G, so under A3 the fixed clean-optimal decoder's excess log loss is exactly D(R) at every error size. Saturation and every step-6 reversal (witness included: fixed decoder gives 1 vs 0.75, agreeing with D and Eq. 8) exist only for a decoder refitted per plan. The deployed network is fixed. 'need not inherit' understates the derivation's own result.", fix: "State L_d = D under A3 for the fixed linear-Gaussian decoder and draw task option (b): for a fixed network the cost reduces to a forward-weighted readout MSE (weighted C_w)."},
        {at: "consequence", issue: "Task item 1 (which orders are invariant to the convention) is unanswered. Under A3 the invariant orders are exactly Loewner-dominated pairs, where every PSD-weighted MSE agrees. For every other pair, scalar targets with loading k ranking by k(N+R)⁻¹kᵀ give both orders. So every reversal is target-convention dependent. With step 1, this meets option (b); the deciding test's capture does not follow.", fix: "Add the Loewner characterisation and recommend stop (b), with this as the recorded reason."},
        {at: "A3", issue: "Saturation matters only where b(R) is large against the margin (2–3-bit cells). There, deterministic clipped affine-group rounding gives signal-dependent error (shrinkage-like, Cov(Y,E)≠0), where step 2 shows the additive score wrongly charges loss. E-0139's 130–270× replay vs independent-injection gap also rules out independent additive error.", fix: "Scope the saturation theorem to cells with measured H_P≈0 and J_P≈0, and show such a cell has b(R) large enough to matter. Otherwise, under A3, it holds only in the small-error regime, where L≈D."},
        {at: "statement", issue: "Unstated assumption: recall loss on the token-rule target is linked to the cap-hit generation failures that make up the verdict gap.", fix: "State it as an assumption with a check, or drop the allocation use."}]
counterexample: "none"
scope: "Under A1–A3 with a jointly Gaussian specified target and a decoder refitted per plan, on clamped replay at the recorded event schedule. For any fixed linear-Gaussian decoder, the cost equals D, and the saturation results do not apply."
open: [{assumption: "decoder adaptivity (A4)", decision_it_changes: "whether any saturating term exists for the deployed network; if not, the line stops (b)", cheapest_check: "argument in hand (Eq. 7 + Woodbury gives L_d = D). Data: one frozen versus per-plan refitted probe on the same replayed reads"},
       {assumption: "A3", decision_it_changes: "whether the concavity, bound (6) and witness apply in the low-width cells where reversals could occur", cheapest_check: "argument: clipping makes error depend on the signal. Data: Cov(Y,E_P)/R_P on one 2–3-bit head replay"},
       {assumption: "target relevance (unstated)", decision_it_changes: "whether any recall score bears on accuracy", cheapest_check: "argument linking repeated-token value recall to cap-hit, or none, which stops the line"},
       {assumption: "regime: b(R) vs margin", decision_it_changes: "whether any locked pair can reverse", cheapest_check: "b(R) from one head-local replay of the widths used at 7 MB"},
       {assumption: "A2", decision_it_changes: "information versus covariance-functional interpretation only", cheapest_check: "held-out conditional fit on calibration documents"},
       {assumption: "A1", decision_it_changes: "replay validity per format key", cheapest_check: "direct versus assembled clamped read on one mixed plan"}]
design: "none: blocker stated, and stronger than the author's. For the fixed deployed decoder, the cost reduces exactly to D (a forward-weighted readout MSE, the observability-Gramian/C_w family). Only an adaptive decoder separates it from D, and the target is a convention."
predictive: "not ready: no derived number for any real pair (C, D, R, b uncaptured). The witness constants are hypothetical. No fitted constant or held-out fact. The rival D/F_C has no numbers on real pairs. The target-to-accuracy link is unobservable."
```
