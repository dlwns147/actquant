## K1
- **title:** Horizon-priced vs short-horizon-with-bias unit costs for the joint KV+state DP, tested against every eligible static cell, including a static plan at the DP's own byte split
- **root_question:** The field decision is whether a hybrid under a per-sequence cap (96/128/160 MB) should run a calibration-priced joint KV+state DP or ship a static per-cap cell. The rival that makes this consequential is that a DP wins only by moving bytes to state, and a static cell at that split would do as well. At each cap, does a DP priced from weights and one short non-benchmark pass beat the strongest eligible static arm by at least 3 points? If one does, is the horizon extrapolation worth at least 2 points over the same DP with only a short-horizon bias term? The decision is unchanged from the judged candidate, so this is a repair and not a new question.
- **contribution:**
  - **If a DP wins and also beats the static plan at its own split:** hybrids get one cap-free search (D-103/D-104) from a short calibration pass. The horizon sub-decision says whether the cost model needs a generation-length factor or only a rounding-bias term.
  - **If the static plan at the DP's split ties the DP:** the finding is the byte split, and the cheaper static plan ships.
  - **If both cost formulas lose to the statics:** these two formulas are retired as DP drivers at 96–160 MB on Qwen3.5-4B MATH 16K. Other calibration-priced DPs are not retired.
- **source_type:** bridge (our observation × a paper's account)
- **source:** Unchanged. Each source still changes the question, the rival or the test.
  - E-0121 p1: the short-cost JNT DP does not beat K3-fp32. Removing it removes the deficit.
  - E-0118 p6: late-window plan scores rank cells at ρ −0.95, early ones at ~0. Removing it removes the horizon hypothesis.
  - E-0118 p2/p5: S20/S30 per-cap results. Removing them leaves the static field undefined, and the S20-vs-S30 gaps set the dev precision.
  - E-0125: a path change shifts accuracy (−1.9 ± 2.3). Removing it would allow reuse of old static scores. It forbids that.
  - arXiv:2609.30950: gives the form of the state steady-state term. It is state-only and NLL-only, with a per-channel approximation that is not a bound.
  - E-0128 p3: the DP takes 0.08 s, so the contest is a swap of cost model.
  - E-0074: ā_h can be read from weights.
- **first_pass:** Stage-2 gap 2, repaired twice. The first repair put DP-T512+μ in the decisive step. This repair answers the two gate rounds (below). It adds all eligible statics, a static plan at the DP's byte split, a short-cost DP forced to that split, the JNT-cost DP, a derived (not fitted) exchange rate, a long-input gate, and a re-sized power statement.
- **thesis:** D1 and D-105/D-104: the joint error model as the unit-cost function of one cap-free search.
- **hypothesis:**
  - **State cost.** For head h with codec c, the readout cost is c_h(c,T) = F_h·[σ²_{h,c}(1−ā_h^{2T})/(1−ā_h²) + μ²_{h,c}((1−ā_h^T)/(1−ā_h))²].
  - **KV cost.** For attention layer l at b bits, the cost is c_l(b,T) = F_l·D_l(b)·ρ_l(T).
  - **How the inputs are fixed.**
    - ā_h comes from A_log/dt in the weights.
    - σ, μ, D_l(b) and F_h, F_l come from one forward-and-backward pass over the GGA calibration set (32×2,048 non-benchmark tokens, reused). F_h is the squared gradient of the loss at the head's state readout. F_l is the squared gradient at the layer's attention output.
    - ρ_l(T) is the share of attention mass on non-window tokens at position T. It comes from one teacher-forced pass over a non-benchmark 16K document.
  - **No fitted exchange rate.** F_h and F_l share one loss unit (nats²), so KV and state cost sit on one scale. JNT instead fitted a single α/β. No parameter in either DP is fitted to any accuracy, so Step 0's read of the 41 E-0118 cells cannot be circular and D-005 is respected.
  - **Prediction.** The T=16K and T=512 DPs price slow heads differently, because ā^512 ≈ 1 under-prices them in the short DP. DP-T16K moves bytes to slow-head state protection and away from 2-bit-read layers relative to DP-T512+μ. The effect is largest at the caps where they differ.
  - **Second mechanism, kept out.** Re-pricing online with the remaining horizon is a different intervention. It needs a search per cap and length, which D-104 rules out, so it is weaker.
- **rival:**
  - **(a) Byte-split account.** A DP wins only because it puts more bytes into state, as S30 > S20 at 160 MB does in E-0118. It predicts that a static plan at the DP's own state bytes (S@DP) ties the DP.
  - **(b) Bias-only account.** DP-T512+μ ≈ DP-T16K. Horizon pricing adds nothing beyond bias.
  - **(c) Strongest-static account.** The best of K3-fp32, S20, S30, K3×S20 and S@DP is unbeatable by +3.
  - **Counterexample on one decisive panel.**
    - At 128 MB the decisive panel gives S20 78.5, S30 78.0, S@DP 81.5, DP-T512+μ 81.8, DP-T16K 82.0.
    - Both DPs beat the old statics by +3.3 to +3.5, so the old WIN clause would fire.
    - The new clause compares against the strongest eligible static, which now includes S@DP. DP-T16K − S@DP is +0.5, so WIN fails and the static plan ships.
  - **Second counterexample, the S30 attack.** S30 is a static arm at every cap on the fast path. The old S30 score is not reused.
  - **Third counterexample, horizon claim.** Both DPs win and Δ = [−2.4, −0.2]. The interval is neither above −2 nor below −2, so no horizon claim is made.
- **estimand:**
  - **Primary:** the paired accuracy difference, lead DP minus the strongest eligible static arm in the same decisive panel. It is pooled over the three caps and clustered by problem.
  - **Horizon selection:** Δ = DP-T512+μ minus DP-T16K, pooled over the caps where their locked plans differ, clustered by problem.
- **poc:**
  - **Step 0 (CPU, about 1.2 GPU-h for the calibration passes).**
    - Compute σ, μ, F, D and ρ(T) from non-benchmark text.
    - Compute the full DP fronts of DP-T16K, DP-T512+μ and the JNT-cost DP.
    - Lock the plans per cap, including S@DP and SM (below).
    - Read, without any gate, the 41 E-0118 cells for per-cap argmin regret (against the last512 regret of 2.2–3.1) and the global Spearman. The global ρ no longer kills anything, because a weak global rank can still pick each cap's best cell.
    - From the existing E-0118 per_unit rows, estimate the per-problem covariance across caps and the item-versus-seed variance split, to set the seeds per problem and the sizes below.
  - **Step 1 (dev, 120 items × 3 seeds, caps 96/128/160, E125_FQ path for every arm).**
    - Static arms: K3-fp32, S20, S30, K3×S20, and S@DP. S@DP is the E-0118 state knapsack with the fp32-head option, re-run at DP-T16K's state-byte budget with uniform K3 KV. It is the cheaper deployable recipe at that split.
    - DP arms: DP-T16K, DP-T512+μ, the JNT-cost DP, and SM. SM is a short-cost DP forced to DP-T16K's KV/state byte split. It is diagnostic only and is never decisive.
    - Plans that are byte-identical at a cap run once. Every arm gets a one-item smoke and a known-answer check first.
    - Long-input gate (about 2 GPU-h): the lead DP vs PK on HELMET json_kv 16K/32K and RULER-hard 32K (CHARTER D1: no loss on long input).
  - **Step 2 (decisive, fresh units).**
    - Units: problems from the E-0111 screen pool with A0 length ≥ 4K, excluding the E-0118 dev items and the 556 E-0111 locked items. Item supply is not verified (see arithmetic).
    - Arms per cap: the lead DP, S@DP, and the strongest other static. Add the second static if its dev gap to the strongest is under 2.2 points. Add DP-T512+μ only where its plan differs from DP-T16K's.
    - Scorer: finalize87, cap 16,384, boxed answer, capped = 0.
    - The unit is the problem. Seeds and caps are clustered within it. Cluster bootstrap for every interval.
    - Size: N problems from the sizing rule in `arithmetic`. If N is below 300, the PI is asked for GPU-hours instead of running an under-powered test.
- **win_kill:** The contest only. Recipes: the statics (K3-fp32, S20, S30, K3×S20, S@DP), JNT-DP, DP-T512+μ, DP-T16K.
  - **Step 1 decisions (descriptive, 120 items):**
    - **Proceed** if a new DP beats the strongest static pooled by ≥ +3 (point estimate) with no cap below −2 (point estimate) and the long-input gate shows no loss (DP − PK, 95% LB > −1.5; basis: E-0118 p7 PK-vs-state-plan differences of −0.1 to +0.8 at SE 0.5–1.0).
    - **Retire** both new formulas if both pooled 95% upper bounds are < +3. That retires only these two cost formulas as DP drivers at 96–160 MB on this model and task. It does not retire other calibration-priced DPs, and JNT stays lost.
    - **Hold** in between. The decisive size is set from the dev covariance. Run it only if it fits within 64 GPU-h.
  - **WIN for DP d (Step 2):** all of the following.
    - d − strongest eligible static ≥ +3.0 pooled (point estimate), with the paired 95% LB > 0.
    - No cap's point estimate below −2.0.
    - The long-input gate passes.
    - **What ships:** d is D1's allocator and enters the contest against GGA+PW, PM-KVQ and KIVI.
  - **Static plan at the DP's split:**
    - If d − S@DP has a 95% upper bound < +3, S@DP ships. The DP is retired as a shipping recipe, and the finding is the byte split.
  - **Other recipe outcomes:**
    - **Only one DP wins:** that DP ships.
    - **Both DPs win and their plans coincide at every cap:** one ships and horizon is not separable.
    - **A DP's interval crosses +3 or 0:** inconclusive, and the strongest static ships meanwhile.
    - **Static strongest at some cap:** if the DP loses at that cap, that cap's static cell ships there.
    - **JNT-DP:** it is retired if neither new DP beats it by ≥ 1.0 pooled.
  - **Horizon sub-decision (only if at least one DP wins and the plans differ at ≥ 1 cap):**
    - **LB(Δ) > −2:** the extrapolation is not worth 2 points, so the short DP with μ suffices. Ship it if it wins.
    - **UB(Δ) < −2:** the extrapolation is worth more than 2 points. Ship DP-T16K and price units at the generation horizon.
    - **Otherwise:** undecided. The DP with the higher decisive point estimate ships, flagged. The calibration cost difference is about 0.2 GPU-h one-time, with identical serve cost. No horizon claim is made.
    - **Same 2-point bound both ways:** the same margin applies to practical superiority of extrapolation and non-inferiority of the short DP, as the gate required.
  - **Basis for +3 and 2:** the best-static per-cap gaps are 0–5.6 pt (E-0118/E-0121), so a gain below 3 does not change which recipe ships. The 2-point horizon margin is the largest one resolvable at this size, as the power note in `arithmetic` shows.
- **secondary:** None of these is needed for WIN.
  - DP-T16K − SM in dev. If ≤ 1, the gain is the byte split and the horizon price adds nothing. If larger, the within-split allocation matters.
  - Δρ on the 41 cells for horizon (T16K vs T512+μ) and for bias (μ on vs off).
  - A bound-codec short replay on the 41 cells (schedule account).
  - Which heads the two DPs price differently, against ā_h.
  - The KV/state byte split of each DP against JNT's (109.05 / 15.80 MB at 128 MB).
  - The cap-hit vs loop split of each difference.
- **arithmetic:**
  - **Per-arm-cap cost at 360 rows:** 0.65–1.06 GPU-h. This is the gate's arithmetic (13.8–22.2 GPU-h over 21 arm-caps), a projection from E-0118 p5 and the E-0125 fast path.
  - **Step 0:** about 1.2 GPU-h.
  - **Step 1:** up to 27 arm-caps (9 arms × 3 caps) ≈ 17.6–28.6 GPU-h. Duplicated plans reduce this.
  - **Long-input gate:** about 2 GPU-h.
  - **Step 2 sizing rule:** N = (64 − Step 0 − Step 1 − gate − 2 reserve) / (arm-caps per problem × seeds × per-row cost).
    - Per-row cost is 0.0018–0.0029 GPU-h.
    - Worst case is dev at 28.6 GPU-h plus 12 arm-caps × 3 seeds, which gives N ≈ 285–465.
    - With 9 arm-caps (lead DP, S@DP, best other static, over 3 caps) × 3 seeds, N ≈ 390–620.
    - If N is below 300, no under-powered run. N = 550 with 9 arm-caps needs up to ~75 GPU-h in the worst case, i.e. about 11 GPU-h above the 64 GPU-h cap, and that is a PI/user request.
  - **Precision.**
    - Per-cap paired SE is about 2.2·√(120/N) from the measured SE 2.2 at 120 items (E-0118): 1.03 at N=550, 1.2 at N=400.
    - The pooled SE over 3 caps is 0.58–0.70 if the caps are independent. The cross-cap covariance is unmeasured and comes from the Step 0 per_unit rows, so it may be higher.
    - Power for the +3 point clause is 0.50 at true +3, 0.76 at +3.5 and 0.92 at +4, with pooled SE 0.7. The LB > 0 clause alone is above 0.98 at true +3.
    - Power of the 2-point non-inferiority at a true tie, by differing caps: 1 cap, SE 1.03 → 0.52 (N=550), SE 1.2 → 0.38 (N=400); 2 caps → ≈ 0.80 (N=550); 3 caps → 0.93 (N=550), ≈ 0.82 (N=400). The 0.93 holds only when all three caps differ. With one differing cap, the horizon sub-decision is expected to be undecided, and it is reported so.
  - **Unverified feasibility fact:** the supply of unused MATH-train items with A0 length ≥ 4K. The screen pool lists 2,158 items ≥ 4K (A0 length bins 4–8K 530, 8–12K 334, 12–16K 1,294). Whether they are train-split and how many overlap the dev items is not in my records. The cheapest check is a CPU count of the pool minus the 120 dev items and the 556 locked items. If the count is below N, the run waits for a PI decision.
  - **Borrowed effects:** last512 ρ −0.947 and its regret 2.2–3.1 (E-0118 p6, 120 A0 MATH-train traces); K3-fp32 +18.3 / +9.2 / +1.7 over PK (E-0121 p1, unreviewed probe, old path).

```repair
repair:
- {id: "K1", answers: [
  "pre-gate: DP-T512+μ missing from decisive step -> it is a full decisive arm wherever its locked plan differs from DP-T16K's, with the Δ rule in win_kill",
  "Codex 1: S30 at 96/128 and S20 at 160 were excluded as static rivals -> every byte-feasible static (K3-fp32, S20, S30, K3×S20, S@DP) runs on the E125_FQ path at every cap in dev; the strongest per cap, plus the second when within 2.2 points, runs in the decisive panel; WIN compares against the strongest static in the same panel",
  "Codex 2: an interval like [−2.4, −0.2] adopts T16K yet is compatible with values inside and outside the margin -> the same 2-point bound applies both ways; LB > −2 means short suffices, UB < −2 means extrapolation required, anything between is undecided and makes no horizon claim",
  "Codex 3: global rank correlation < −0.7 cannot kill per-cap selection -> the Step 0 kill is removed; Step 0 reads per-cap argmin regret and global ρ only, and nothing is fitted to accuracy",
  "Codex 4: independent unit is the problem; 52% non-inferiority power when plans differ at one cap -> clustering by problem; power stated as 0.52 / 0.80 / 0.93 for 1 / 2 / 3 differing caps (0.38 / – / 0.82 at N=400); 0.93 is not generalised; the sub-decision is expected to be undecided when only one cap differs",
  "Codex: do not retire all calibration-based DPs on failure of two formulas -> a double failure retires only these two formulas at 96–160 MB on this model and task",
  "Claude 1: F_h/F_l exchange rate not specified and fitting to 41 MATH cells violates D-005 -> F_h and F_l are gradient energies in the same loss unit from the GGA calibration set (non-benchmark), σ, μ, D_l from the same pass, ρ_l(T) from a non-benchmark 16K document; no fitted exchange rate; the 41 cells are only read",
  "Claude 2: byte-split rival also satisfies WIN, no diagnostic arm -> SM (short-cost DP forced to DP-T16K's byte split) runs in dev and is read in secondary; in the contest, S@DP (static state knapsack at the DP's state bytes, uniform K3) is an eligible static, so a DP that only moves bytes cannot WIN, and the static plan ships",
  "Claude 3: no long-input no-loss gate -> HELMET json_kv + RULER-hard 32K, DP vs PK, LB > −1.5, as a WIN clause",
  "Claude 4: power only holds when all three caps differ -> power by differing-cap count and the sizing rule stated; N < 300 triggers a PI request instead of an under-powered run"
  ], changed: "test and comparators: all eligible statics plus S@DP in the contest, a diagnostic SM arm, the JNT-cost DP arm, derived rather than fitted costs, a long-input gate, a symmetric 2-point horizon rule, clustered precision with an explicit sizing rule and the PI-approval threshold; mechanism and equations unchanged", dropped: ""}
```

```searches
searches: []
refs: []
papers: []
```
I ran no new searches. Everything the repair adds (S@DP, SM, the JNT-cost DP, the shared-loss gradient-energy pricing and the long-input gate) is in-house or already on the map.
