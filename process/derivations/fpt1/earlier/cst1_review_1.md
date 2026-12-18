I'm reviewing as a proof: the mathematics holds, but what it adds to the decision is already known. Every step follows, the counterexample in step 3 checks out exactly, and decision (b) follows. The decision content, though, was already established. vsp1's Theorem 3 says that without value information, no pre-scoring output can identify the sign of an accuracy difference, and K1's risk is such an output. E-0073 also measured the closing-position score with the wrong sign. What is new here is narrower: the close-only specialization, and a counterexample that holds the p5 share and K1 fixed at once.

**1. Steps.**
- **Step 1:** the finite-horizon telescope is the standard one (vsp1 step 1). Because K_X − K_B = δ(K_{B,c} − K_{B,n}), D = Σ d_X δ g_B is exact.
- **Step 2:** the add-and-subtract split is exact. The three terms sum to J(A) − J(X). The bound min(1, Σ d_A TV) follows from the same telescope with V_X ∈ [0,1].
- **Step 3:** I recomputed the construction:
  - cap rates are 1/4 (A) and 3/8 (B);
  - accuracy is 3/4 for A and c/4 + 3/8 for B;
  - X's accuracy is c/2 + 1/4, so D = c/4 − 1/8 = ±1/8 or 0;
  - the p5 share is (3/8 q − 1/4 q)/(1/8) = q;
  - R_B = 3/8 and R_A = 5/16, or 3/8 when finish-side p_A = 3/4.
  
  B stays the worse plan in all three cases, so the "worse minus better" p5 formula applies as written.
- **Steps 4–5:** both are linear programs over a box. The sharpness claim is explicitly limited to the information model where each coordinate is free, which is needed because V_continue nests g_B at later histories. The dominance condition s(y) ≥ 0 for every y is necessary and sufficient. The identity D = λS + ∫δ d(ν − λμ) is correct, and the condition λ|S| > b is sufficient.
- **Step 6:** if B is greedy with respect to V_B on the histories X visits, then δ g_B ≤ 0 term by term. That is correct.
- **Step 7:** ∂p/∂a = p(1 − p)/τ on a fixed support is correct, and so are the cases where the observable is constant.

I found no gap.

**2. Counterexample to the statement:** none. The assumptions do not tie the K1 generic histories to the target histories. In the construction, the sign flips through g_B (B's correctness after closing) while δ stays fixed. So making the plans realizable at equal bytes would not restore identification.

**3. Assumptions.**
- **A1/A2 (scope):** the hybrid X needs p_A(h) on B's trajectory. That means running A's cache on the same token prefix. If the packed state is not a deterministic function of the prefix, the X you would implement differs from the X defined here. Two known sources of nondeterminism are batch-dependent kernels and bf16 replay noise; the memory notes record runs that diverge token by token. Conditioning on the continue/close decision changes the posterior over B's state, so B's integrated kernels differ under X and under B. The fix is to define h as including both caches, or to restrict to deterministic-replay paths.
- **A3** is used and correct. Its only available range is [−1, 1].
- **A4:** the real scorer accepts a single gold equivalence class, so the allowed set is smaller than the model assumes. Even so, any tighter bound needs gold, which keeps it out of a benchmark-free cost.

**4. Consequence (b):** follows. Consequence (a) is correctly made conditional on A3.

**5. Value.** As above, the decision content restates vsp1's Theorem 3 together with E-0073 (S_stop: GGA+PW −0.24 dlogp alongside equal or higher cap rates). Steps 1–2 are Yan et al.'s performance-difference lemma, and step 6 is a Bellman/policy-improvement result. The feasibility numbers check against the facts:
- 3.47 = 1.96 × 1.77 and 4.96 ≈ 2.80 × 1.77;
- ρ = 0.638, +0.27 detected in 87 %, and live C_w at +0.043;
- E-0073's 0.37 / −0.03 / 0.41 and 0.77 / 0.89 / 0.93.

The counterexample also matches only the p5 share. It does not match p5's other numbers: 61.5 % of capped rows state the answer, and 58.8 % of finished-wrong rows do.

**6. Design:** `none` comes with a valid blocker. The conditional test is ordered correctly.

```proof_review
verdict: "known"
points: [{at: "statement", issue: "Decision content (no benchmark-free stop observable fixes the sign; K1 parked; Eq. 8 stays) is a special case of vsp1 Theorem 3 (pre-scoring outputs cannot identify the accuracy sign without value information). E-0073 already showed the closing-position stop score with the wrong sign (GGA+PW -0.24 dlogp, cap rates not lower). The new content (close-only decomposition, joint p5+K1 counterexample, box/dominance bounds, Bellman sign, sampler constancy) is a narrow specialization of standard results (Yan et al. performance-difference lemma, a linear program over a box, policy improvement).", fix: "Cite vsp1 Thm 3 and E-0073 (b2) as the source of the decision; present cst1 as the close-only instance that answers task items 1-4, not as a new allocation result."},
        {at: "A1", issue: "X evaluates p_A on B's trajectory, which needs A's cache on the same prefix. If the packed state is not a deterministic function of the token prefix (batch-dependent kernels, bf16 replay noise), conditioning on the close/continue decision shifts the posterior over B's state. The implemented hybrid then differs from the defined K_X = p_A K_{B,c} + (1-p_A) K_{B,n}, and the deciding test's X/B measurement would not estimate D.", fix: "Define h to include both execution states, or restrict D to deterministic-replay paths; check byte-identical packed state for one prefix across two batch compositions."},
        {at: "step 3", issue: "The construction matches only the p5 pooled share (q = 0.482). It does not match p5's other facts (61.5% of capped rows and 79.9% of worse-only capped rows state the right answer; 58.8% of finished-wrong rows do). It is still a valid non-identification witness for the share the task names.", fix: "Use plan-specific rates with 3 q_B - 2 q_A = 0.482, e.g. q_B = 0.60, q_A = 0.659. g_B and D are unchanged."}]
counterexample: "none"
scope: "Holds for any pair of history-conditional policies with a common cap and scorer. The identification claim for implemented W4/K3/GGA+PW hybrids needs the execution state to be a deterministic function of the prefix, or h to carry both caches. The p5 witness reproduces the pooled share only, unless it is refit with q_A != q_B."
open: [{assumption: "A3", decision_it_changes: "Whether option (a) can ever hold: a sign guarantee for the close-only effect on the target occupancy", cheapest_check: "Argument: any l, u tighter than [-1,1] needs branch values on target items (gold or a verifier), so no benchmark-free version exists; otherwise forced-branch generation on held-out items for one equal-byte pair"},
       {assumption: "A1", decision_it_changes: "Whether the conditional X/B deciding test measures D at all", cheapest_check: "Replay one non-benchmark prefix under two batch compositions and compare packed state bytes and close mass"},
       {assumption: "A2", decision_it_changes: "Whether D is defined where nucleus/top-k removes close tokens from B but not from A", cheapest_check: "Use data in hand: one-request replay of sampler support at a closing position for two widths (the K1 parity check already planned)"},
       {assumption: "A4", decision_it_changes: "Only the sharpness of the step 5 range; not the decision", cheapest_check: "Argument: with a single-gold scorer the bound requires gold, so it cannot enter a benchmark-free cost"}]
design: "none: blocker valid — no checkable, benchmark-free bound on target-occupancy branch values (A3); the conditional X/B then A/B test is ordered correctly but is not a design."
predictive: "not ready: the only derived numbers are internal to the construction (D in {-12.5, 0, +12.5} pp, R = 0.5 under empty support). No fitted constants, no held-out intervention fact, and no point prediction for a real plan pair that separates it from whole-trace dNLL or Eq. 8."
```
