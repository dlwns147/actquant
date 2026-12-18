I reviewed derivation tbr1 from its files only. The algebra is correct and I found no counterexample to the statement. The verdict is **`known`**: every piece is a standard result or already in the earlier derivations, and the decision it reaches is the same as the Codex gate's PARK. It is **predictive: not ready**.

The most important problem is not in the proof but in what the screen would show. A resolved "reversal" can happen even when plans A and B write exactly the same tokens.

## 1. The reversal can come from the reference plan, not from token identity

One anchor, two tokens:
- Token laws: p_A = p_B = (1, 0); reference p_R = (0, 1).
- Payoffs: Y_R = (.5, .5), Y_A = (.4, .6), Y_B = (.5, .3).

Results:
- **Intact score:** F_A = .4 and F_B = .5, so g_F = −.1 and the intact score prefers A.
- **Direct score:** d_A = 0 and d_B = −.1, so g_D = +.1 and the direct score prefers B.
- **Policy term:** g_M = −.2, which is below −g_D. It sits exactly at the step-3 bound H_AB = .2.

So the screen certifies a reversal even though TV(p_A, p_B) = 0. The derivation's own step-3 example (p_A = p_B, g_M ≠ 0) already shows this, but it never draws the conclusion.

Two further facts follow:
- **Only the direct selector depends on the reference.** The challenger, argmin F_b, does not depend on R at all.
- **The paired split removes the artifact.** With R set to A or B, g_D becomes the paired direct term D_AB = ⟨p̄·(Y_A − Y_B)⟩, and g_M becomes M_AB, which is bounded by TV(p_A, p_B). In the example D_AB = −.1 = g_F, so there is no reversal.

Consequences 1–3 and obligation 2 ("resolved opposite signs establish a short-proxy reversal") therefore don't support answer (a), which requires that M reverses D *by changing the sampled token*. The candidate's secondary analysis made this distinction; the derivation dropped it.

## 2. The proof, step by step

All of the following hold:
- Step 1: the error recurrence and the gated-RMS differential, including the ε/s² radial suppression.
- Step 2: the d + m = F_b − F_R identity, the softmax Jacobian, and M = 0 under a constant sampler.
- Step 3: the bound |(p − q)·f| ≤ osc(f)·TV, and the telescoped interaction bound by the mixed second differences κ_hk.
- Step 4: the sigmoid counterexample to additivity (σ″(−1) > 0).
- Step 5: the tail bounds (the centring at ½ is legitimate), the variance decomposition, and the numbers:
  - n > 196, since (2.8 × .10 / .02)² = 196
  - a half-width of .035 at 64 prefixes
  - about 146 GPU-s per source
  - Hoeffding ranges of 4 (D) and 2 (F)
  - a 7.8-point MATH half-width and +12.8 needed for +5
- Step 6: the A5 algebra and the sign counterexample.

## 3. Assumptions and scope

- **A3 is false for most of the deployed 7 MB path.** In E-0142 p1, the per-layer relative state error at token 4,096 is 0.26–1.26. Layer-22 heads are 3,824× too large, and that layer is mostly 2-bit. The step-2 claim that D and M are first order has no domain past roughly 4K tokens, which is where the doubled late weight falls. Only the finite identity in step 3 remains.
- **Task item 1 is only partly answered.** The term-by-term leading-order comparison holds per anchor. But if rounding errors are mean-zero and independent of the Jacobians (the assumption Eq. 8 itself uses), both first-order terms average out. The comparison is then second order, and that is not derived. The derivation also concedes that Eq. 8 is "a different surrogate", not a limit of its cost.
- **A5 cannot be observed without benchmark data.** That is the cst1 limit, so the deployment claim needs a natural-generation verdict.

## 4. Feasibility

- **The TV pre-screen saves no cost.** Checking H_AB ≤ g_D needs g_D, which needs Y_A, Y_B and Y_R on the same token supports that M uses. So the "common TV test" costs as much as computing g_F directly.
- **"No matched c" is only partly true.** E-0155 p2 gives a lower bound on per-source cost: about 6.7 GPU-s per plan per 16K forced trace with K3 on (0.93 GPU-h for 21 plans × 24 traces). E-0154 p1 gives 152 s per plan on the per-token path. This bounds how many bank plans fit in the 146 GPU-s per source before any branch replay.

## 5. Rival and design

- **The strongest benchmark-free rival is missing.** That is E-0155 p2's whole-plan K3-on replay distance: Spearman .715, 11 of 12 misorders right, split-half .993. It is not on the rival slate. The challenger argmin F_b is itself a whole-plan proxy, so this is the baseline it has to beat.
- **The design depends on an unspecified reference.** The "independently obtained" reference R is undefined and has no eligible artifact, yet it decides what the direct rival picks.

```proof_review
verdict: "known"
points: [{at: "consequence", issue: "A resolved reversal (ĝ_D>0, ĝ_F<0) does not show that sampled-token identity reverses D. Example: p_A=p_B=(1,0), p_R=(0,1), Y_R=(.5,.5), Y_A=(.4,.6), Y_B=(.5,.3) gives g_F=−.1, g_D=+.1, g_M=−.2=−H_AB with TV(p_A,p_B)=0. The reference-relative D picks up a payoff difference weighted by the reference law. Only the D selector depends on R; argmin F_b does not. Answer (a) and obligation 2 therefore do not follow from the screen.", fix: "For the nominated pair, also compute the paired split, which is the same for R=A or R=B: D_AB=⟨(p_A+p_B)/2·(Y_A−Y_B)⟩ and M_AB=⟨(p_A−p_B)·(Y_A+Y_B)/2⟩, with |M_AB|≤⟨osc·TV(p_A,p_B)⟩. Credit token identity only if M_AB is resolved and its sign carries g_F against D_AB. Otherwise report the result as a disagreement caused by the choice of reference."}, {at: "A3 / statement (first-order claim)", issue: "E-0142 p1: per-layer relative state error 0.26–1.26 at token 4,096 and a 3,824× head-norm blow-up in layer 22 on a 7 MB plan. The small-perturbation regime does not hold where the doubled late weight falls. Separately, under the mean-zero independent-error assumption that Eq. 8 uses, both first-order terms average to zero in ⟨·⟩, so the leading-order comparison the task asks for is second order and is not derived.", fix: "Limit the Taylor statement to early anchors and wide heads, or derive the second-order terms of ⟨D⟩ and ⟨M⟩ (the softmax Hessian plus half of δp·δY) under the Eq. 8 error model. The decision then rests on the finite identity of step 3 alone."}, {at: "step 5 / blocked_by (feasibility)", issue: "The 'cheap' TV exclusion needs g_D, and g_D needs every crossed branch payoff Y_A, Y_B, Y_R on the same supports M uses. It therefore costs as much as computing g_F. 'The record supplies no matched c' ignores the E-0155 p2 prefix cost (~6.7 GPU-s per plan per 16K forced trace, K3 on) and E-0154 p1 (152 s per plan, per-token path). These bound c from below against the 146 GPU-s per source limit.", fix: "Drop the TV pre-screen as a cost saving, or pair it with a cheaper bound on g_D. Project c as (bank size + 1) × prefix cost + branch cost from these records before the timed shard."}, {at: "rival", issue: "The rival slate leaves out the strongest benchmark-free plan score on record: E-0155 p2 whole-plan K3-on replay distance (Spearman .715, 11/12 misorders right, split-half .993). argmin F_b is a whole-plan proxy of the same kind.", fix: "Add replay distance at equal GPU cost as the mechanism rival and state where F_b and replay order the bank differently."}]
counterexample: "none against the statement. Against the consequence: p_A=p_B=(1,0), p_R=(0,1), Y_R=(.5,.5), Y_A=(.4,.6), Y_B=(.5,.3) gives a certified D-versus-F reversal (g_D=+.1, g_F=−.1) with zero A/B token-law difference."
scope: "The identities (d+m=F_b−F_R, reversal iff g_M<−g_D, |g_M|≤H_AB, the I_f bound, the tail and variance bounds) hold under A1–A2 for any common reference. 'Reversal' means only that the R-weighted fixed-law proxy and the intact proxy disagree. It is not token mediation unless M_AB is resolved. The Taylor/leading-order claims hold only where A3 holds, which E-0142 p1 rules out late in 7 MB generation. Nothing transfers to capped accuracy without A5."
open: [{assumption: "A5 (proxy-to-capped transfer)", decision_it_changes: "whether any proxy reversal justifies the S3 matched contest", cheapest_check: "argument (cst1): no benchmark-free check exists; only a frozen pair scored on fresh natural generations"}, {assumption: "choice of reference R (implicit in A2)", decision_it_changes: "which plan the D-only rival nominates, and whether a reversal is token-mediated", cheapest_check: "argument / data from the same shard: recompute g_D with R∈{A,B} (D_AB) from cells already needed; no extra replays"}, {assumption: "A4 (shape stability)", decision_it_changes: "whether n≈197 sources is enough or b_k swamps a .025 gap", cheapest_check: "data in hand (E-0142 p1: batch composition moves the first token divergence to a median of 21 tokens) to argue for a single locked shape; then identical-plan replays at that shape in the timed shard"}, {assumption: "A3", decision_it_changes: "only whether a headwise first-order table can be used for candidate generation", cheapest_check: "data in hand: E-0142 p1 per-layer relative errors by position; two-scale perturbation on early anchors only"}, {assumption: "A1 (packed parity, PW cadence)", decision_it_changes: "whether any screen result is about the deployed codec", cheapest_check: "one-item smoke with bytes, masks and queue snapshots"}]
design: "unsupported: 'none for deployment' has a valid blocker (A5, unmeasured H_AB/g_D). But the proposed screen's reference R is undefined (no eligible artifact) and decides the D-only rival's picks. Its pass condition (opposite signs) does not separate token mediation from reference weighting. Its rival slate omits E-0155 p2 replay distance. Its TV pre-screen saves no cost. The screen is otherwise the Codex gate's PARK 'missing' measurement."
predictive: "not ready: no derived values of H_AB, g_D or g_F for any real bundle. The .025/.10/.005 inputs are planning values from candidate_K2, not fitted constants. There is no held-out fact. The rival's prediction is stated only as a sign ('D prefers B'), not as a number on shared facts. Replay distance's prediction is absent. The transfer term A5 the decision needs cannot be observed without benchmark data."
```

**Why `known`:**
- The D + M split is Kitagawa's symmetric decomposition, cited by the author.
- The bound |E_p f − E_q f| ≤ osc(f)·TV is standard; tvs1 Theorem 1 already uses it.
- Singleton prices cannot certify a plan, and whole bundles need joint replay: tvs1 Theorem 3 and the E-0128 p24b sub-additivity record.
- The policy term over the full horizon is the performance-difference identity, vsp1 eq. (3).
- There is no benchmark-free sign guarantee: cst1.
- The rest is Hoeffding, the law of total variance, and mixed differences.
- The decision itself (no GPU run, a timed 8 GPU-h screen first) is word for word the `missing` line of the Codex gate.
