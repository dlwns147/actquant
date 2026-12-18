# Candidates (batch 261219-0458-IP4E; order random; source hidden)

## K2
- title: A closed-loop stability screen as a step added to state allocation, contested against the frozen best plan and a live-readout-error control at 7 MB
- root_question: With the PW-S8 codec and 7.00 MB fixed, should state allocators add a check that flags head-widths whose quantized state drifts away from fp32 under the whole plan's own closed loop on forced non-benchmark text? Two conditions decide it. (i) The screened Eq. 8 DP must beat the same number of width raises chosen by live post-norm readout error (C_w) by ≥4 MATH points. (ii) The screen must lift the best frozen 7 MB plan by ≥3 points. If either holds, allocators add the screen; if neither does, the E-0142 blow-up is retired as an allocation signal.
- contribution: Some low-width heads under max-scale re-encoding drift away from their fp32 state only inside the full quantized plan. If a plan-conditioned stability screen picks better width raises than C_w and improves even the best frozen plan, then state allocators (GGA+PW, PACE, STEP) gain a cheap closed-loop step that their reference-trajectory costs lack. If it does neither, the drift is a harmless artifact of the RMS-normalized readout and allocators can ignore it.
- source_type: bridge (our observation x a paper's account)
- source: (1) E-0142 p1: under P52DB7, GDN layer 22 head 16 (26 of 32 heads in that layer at 2 bits) has a median norm 3,824× fp32 at token 4,096, and it is the same head in 98.5 % of traces. Without it there is no question. (2) pi_facts, E-0154 p1 table: across 20 stored plans the width of that head does not follow accuracy (2 bits in P73HX1017 at 55.8 %, 6 bits in P138C at 27.9 %), and its norm was measured under P52DB7 only. Without it a plan-independent screen would look sufficient; this fact forces the screen to be plan-conditioned. (3) Code fact, modeling_qwen3_5.py 587/734: the per-head RMS readout hides any radial error at the step it occurs, so a blow-up can be harmless. Without it the rival "harmless" loses its basis. (4) arXiv:2610.15139 §5: the scale fed back from the state is the published cause of norm runaway, and norm stability and functional loss can be separated. Without it the drift has no mechanism in the deployed codec family. (5) arXiv:2610.39931 §4.3.2: PW-S8 re-encodes with a scale taken from current values, so that feedback is present in our codec. arXiv:2611.12127 and arXiv:2611.38968 (frozen writes) are dropped from the source: they changed neither question, rival nor test.
- first_pass: Stage-2 candidate K2 (lead L2). Changes: the screen is now plan-conditioned; the matched-count control ranks heads by C_w instead of Eq. 8; P73HX1017 is a deployment comparator, with and without the screen; my claim that Eq. 8 gives radial error zero price is withdrawn.
- thesis: G-80 state model, frontier state rows 1–3, open item (b) scale–state feedback: does closed-loop drift add information that reference-trajectory costs (Eq. 8) and the live readout error (C_w) do not?
- hypothesis: **Screen.** Plan-conditioned drift D_h(b | P) is computed on a whole-plan forced-token replay of plan P with W4 + K3 + PW-S8, over 24 non-benchmark DeepScaleR traces (p76), with an fp32 shadow state per head. D_h is the slope over t ∈ [2K, 16K] of log(‖Ŝ_t‖ / ‖S_t‖). A head-width is unstable if D_h > 0 with a 95 % lower bound above 0 across traces. A falling fp32 denominator counts as drift: a quantized state that does not decay while the reference does is the same closed-loop failure.

**SDP.** (a) Run the Eq. 8 DP. (b) Replay the resulting plan. (c) Forbid the unstable head-widths and run the DP again. Repeat until no head is unstable, or for at most 3 rounds. Eq. 8 costs are unchanged.

**Screen applied to a frozen plan, H+S.** Raise every unstable head of P73HX1017 one width step. The bytes come from the heads with the lowest Eq. 8 cost that stay stable when lowered, checked by one replay.

**Prediction.** Drift is plan-dependent: head 22/16 drifts under P52DB7 but not under P73HX1017. The best plans hold fewer unstable head-widths than the worst ones.

**Second mechanism, rejected.** A zero-byte norm control, the scale ceiling of 2610.15139, is weaker: it changes the codec, which the user fixed, so it can only serve as a diagnostic.

**Correction.** Eq. 8 does price radial error, because ‖G⊙ΔS‖² is not zero when GᵀS = 0 (objection). Its gap is that it prices single writes at the fp reference and so cannot see the accumulated closed-loop drift.
- rival: **Directional-damage rival (objection 1).** The screen only proxies directional rounding error. A C_w-ranked lift of the same number of heads then matches SDP. Excluded outcome: SDP − C′ ≥ +4 while the rival holds.

**Deployment rival (objection 2).** The frozen P73HX1017 (55.8 %) ships at 7 MB at zero build cost. It is ineligible only as a benchmark-free method: it was built after accuracy was seen (G-89), and recreating it costs accuracy runs. Using it costs nothing, so it is the deployment bar.

**Method incumbent.** The Eq. 8 DP, P52DB7, 46.7 %. The published GGA+PW rule (24.2 % near 4.45 b/value, E-0136) is weaker and only reported.
- estimand: Two paired MATH dev accuracy differences on the same items and seeds: SDP − C′, and H+S − H.
- poc: **Step 0** (feasibility, about 3–4 GPU-h). Run D_h for every head on whole-plan replays of P52DB7, P73HX1017, P69HG7, P56GC7 and P64JD7, using the E-0155 p2 replay harness with norm logging added. Stop rules:
  - If no plan has an unstable head-width, KILL before any accuracy run.
  - If P73HX1017 and P69HG7 hold as many unstable head-widths as P56GC7 and P64JD7, KILL.
  - If P73HX1017 has none, drop the H+S arm (S changes nothing there) and record that the best plan is stable.

Missing feasibility fact: whether the E-0154 C_w table exists per head and width at 2–3 bits. Check its arrays first. If it does not, build it with the E-0154 harness (about 2 GPU-h).

**Step 1** (premise and cause). This is the check E-0142 names: P52DB7 with only head 22/16 at 16 bits from the start (+28 KiB, 0.4 % of bytes, used as a diagnostic). Control: a stable 2-bit head of the same layer at 16 bits. Radial oracle (diagnostic only): rescale head 22/16's quantized state to the fp32 shadow norm after each re-encode, keeping its direction. Run on 120 dev items × seeds 6–9.

**Step 2** (contest). Arms:
  - A = P52DB7 (stored)
  - SDP
  - C′ = Eq. 8 DP with the same number of 2→3 raises chosen by C_w, at equal bytes
  - H = P73HX1017 (stored, seeds 6–9)
  - H+S

Run seeds 6–9, then replicate all arms on seeds 10–13. Scorer finalize87, cap 16,384, W4 + K3. Report cap rate. Packed peak and throughput are checked once for each new arm.
- win_kill: Two decisions, each settled by its own contrast.

**D1, benchmark-free allocator.**
  - WIN if SDP − C′ ≥ +4 and SDP − A ≥ +5, each with a pooled paired 95 % lower bound > 0. The screen enters the state model's allocator.
  - KILL if SDP − C′ < +2. C_w ranking takes the screen's place, or Eq. 8 if C′ − A < +2.
  - Otherwise inconclusive, and the incumbent stays.

**D2, what ships at 7 MB.**
  - If H+S − H ≥ +3 with lower bound > 0, ship H+S. The screen then improves even the best frozen plan.
  - If the H+S − H interval lies within ±3, call it a tie and ship H (no build cost).
  - If SDP ties H (|SDP − H| < 3, interval inside ±3), ship SDP, because it transfers to other budgets and models and H does not.
  - If H beats SDP by ≥ 3 (lower bound > 0), ship H at this operating point only and keep the D1 outcome for other budgets.

**Full retirement.** If both SDP − C′ < +2 and H+S − H < +2 hold, the stability screen is retired for PW-S8 at 4.45 b/value.

**Counterexample checks.**
  - Directional rival true: SDP 53.0, C′ 52.6, A 46.7. D1 fails because SDP − C′ = +0.4. C′ or Eq. 8 is chosen and nothing wrong ships.
  - Objection 2: H 55.8, SDP 53.0, H+S 55.6. D2 ships H, and D1 still asks for SDP − C′ ≥ +4 before the screen becomes a method.

Margins: +4 is about 2.5 pooled SE. +3 is about 1.9 SE. +5 is about 2/3 of HG7 − DB7.
- secondary: (1) Step 1: the 16-bit head versus the 16-bit control tests whether the drifting head carries accuracy. The radial oracle versus the 16-bit head separates radial inflation (the oracle recovers) from directional damage (only 16 bits recovers). This answers objection 1's cause point without entering WIN. (2) Whether drift is plan-dependent: D_{22,16} under P52DB7 versus P73HX1017. (3) Share of frozen writes in drifting heads versus stable ones. (4) Whether the count of unstable head-widths separates P69HG7 from P138C (an association only).
- arithmetic: Step 0 is about 3–4 GPU-h for 5 plans × 326K forced tokens. This is my estimate; the cost of the E-0155 p2 replay per plan is unverified. A C_w table, if missing, adds about 2 GPU-h. SDP iterations add 2–3 replays (about 2 GPU-h). Step 1 is 3 arms × about 1.5 GPU-h = 4.5, with the per-arm cost borrowed from E-0136 p3's arm set (split unverified). Step 2 on seeds 6–9 has 3 new arms (SDP, C′, H+S) at about 4.5 GPU-h; on seeds 10–13, 5 arms at about 7.5 GPU-h. The total is about 24 GPU-h, under the 64 GPU-h cap. Precision: paired SE about 2.2 at 120 × 4 seeds (E-0136 p3 and p69 7 MB contrasts) and about 1.6 pooled over 8 seeds. The lower bound clears 0 at observed differences of about 3.2 or more. Bytes: one 2↔3 swap moves 2 KiB plus scales inside 7.00 MB, and packed peak is measured per new arm.

## K4

**title** — Preserve the read response to an old write at 7 MB

**root_question** — The original field decision is which head-width allocation to deploy at 7 MB for W4/K3 long generation with PW-S8. K4 proposed replacing Eq. 8’s local next-token sensitivity with a price for losing access to an old write. The consequential rival is the decision to reuse P73HX1017 or P69HG7, or to select an existing plan with whole-plan replay. Does one write-response-directed, equal-byte exchange improve on those choices enough to pay for fresh calibration?

**contribution** — Test one head exchange within a layer of the strongest stored plan. This holds each layer’s width histogram fixed, so moving precision into layers 10–17 cannot produce the exchange. It also makes the comparison small enough to stop before benchmark generation if the new score selects the same plan as a cheaper recipe.

**source_type** — Bridge.

**source** — Dambre et al. motivate measuring whether a past input can be recovered from a driven system. E-0142 supplies the tension between state error and recoverability. E-0153 supplies the deployment endpoint, where cap hits account for most of the gap among plans. E-0128 p73 shows that KV noise changes the layer prices and that redistributing precision across layers can recover most of the observed gain. E-0154 and E-0155 supply the frozen plans and whole-plan replay comparator. [Dambre et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3400147/) · [E-0128 p73](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0128/results/probes/p73.md) · [E-0154 plan table](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0154/results/p1_plan_table.md) · [E-0155 p2](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0155/results/probes/p2.md)

**first_pass** — Replace the independent whole-plan DP comparison with one within-layer 2↔3-bit exchange off P73HX1017. Start by checking the packed ledger, plan identity, and stored replay scores. Keep the original MATH deployment decision. ZebraLogic is the second qualification setting for a recipe intended to serve both workloads with one plan.

**thesis** — D1-math / G-80 / G-81 state-first. This is a fixed-K3 state-allocation test within the joint KV–state program.

**hypothesis** — Keep K4’s paired payload fork. At write \(\tau\), replay the actual value and the preceding actual value through the same key, gate and fixed suffix. Let \(D_{h,b}(t)=y^1_{h,b}(t)-y^0_{h,b}(t)\) be the difference in projected reads under width \(b\), and let \(d_h(t)=D_{h,\mathrm{FP32}}(t)\). Price the loss of the FP32 response along its own direction:

\[
C_h(b)=\mathbb E_{\mathrm{trace},\tau,t}
 \left[\frac{\big(d_h(t)^\top[D_{h,b}(t)-d_h(t)]\big)^2}
 {\|d_h(t)\|^2}\right].
\]

Use a width-independent FP32 numerical floor to exclude unresolved reference directions. Sample reads at stride 32 after queue exit, with fixed equal weighting of the 32–128 and 160–512 lag bands where reference directions resolve. Record counts and effect estimates for each band. Both payloads start from the head’s own width-specific history, with the actual PW-S8 queue and dynamic scales.

The two payload paths cancel a common additive read displacement exactly. If a resolved pair collapses to the same future-determining packed state, its subsequent response is zero on the fixed suffix and the probe pays \(\|d_h(t)\|^2\). This gives a concrete exchange that magnitude can miss. In scalar units with \(d=1\), suppose head A’s two errors are \(+0.5,-0.5\) at width 2 and \(+0.5,+0.5\) at width 3. Its response penalty falls from 1 to 0 while its mean squared error remains 0.25. If head B has common errors of 1 at width 2 and 0 at width 3, its magnitude penalty improves by 1 while its response penalty stays zero. Response preservation promotes A and magnitude promotes B. These are constructed values. Packed-state collision counting is the weaker intervention because branches can remain distinct in storage while losing the response at the deployed read.

**rival** — Load P73HX1017 and P69HG7 directly, subject to artifact and packed-engine checks. Their historical development accuracies are 55.8% and 53.4%, respectively. They cost approximately zero GPU-hours to reuse. Recreating P73HX1017 entails an accuracy-informed hybrid search, and recreating P69HG7 entails group-pooled costs. Those provenance restrictions apply to building a new benchmark-free scorer. Both width files remain deployment rivals. Include the frozen Eq. 8 head-DP and GGA+PW plans and the plan selected by E-0155’s frozen K3-on distance rule. Reading its archived scores is effectively free, while rebuilding the two-KV-setting, 21-plan replay panel took about 1.9 GPU-hours. Its rank correlation was 0.715 versus 0.638 for Eq. 8, with a paired difference interval of \([-0.146,0.357]\). Also give replay the proposed exchange itself as an option, using the frozen traces and rule. If replay selects that same new plan for less compute, replay owns the deployment choice. Published DAMP and recurrent write-back results motivate the test, but their measured rows use different codecs, units or endpoints and cannot settle this contest. [E-0154 plan table](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0154/results/p1_plan_table.md) · [E-0155 p2](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0155/results/probes/p2.md) · [DAMP](https://arxiv.org/abs/2608.27513) · [Erbas et al.](https://arxiv.org/abs/2609.04490)

**estimand** — Paired percentage-point differences in capped correctness on fresh MATH and ZebraLogic items for the frozen recipes. Pair by item and seed and use the item as the inference unit. Keep model, W4/K3, packed bytes, PW-S8, sampler and 16,384-token cap fixed. Use finalize87 on MATH and the locked ZebraLogic grader. Require matched measured peak memory and the same serving-throughput requirement. Charge incremental build GPU-hours separately from the common cost of running the verdict.

**poc** — First run one nonbenchmark 16K trace through the real 128-token capture path and head replay. Check parity at queue merge, the FP32 directional floor, throughput, and the exact byte ledger. Price widths 2 and 3 for the 768 heads, then restrict exchanges to an existing 3-bit donor and 2-bit recipient in the same layer of P73HX1017. Use six nonbenchmark traces to select one exchange that reverses both the Eq. 8 preference and ordinary paired-payload readout MSE. Freeze the exchange and check it on six untouched traces. Require the trace-level one-sided 95% bounds to establish all three signs on those six traces and report lag-specific counts and contrasts. Layer 22 head 16 has no privileged role. It is already at 2 bits in P73HX1017, and the record contains no single-head causal result for it.

If the signs resolve and the proposed plan differs from the cheaper selectors’ choices, freeze all plan hashes before opening fresh accuracy. Run the named comparators and any additional eligible recipe with a credible claim to serve both settings, deduplicating identical deployments and charging them to the cheapest available route. Use a common first block and prespecified interim looks with valid simultaneous intervals to retire clearly beaten arms before spending the remaining budget. A contender that remains eligible and unresolved at the budget limit blocks a deployment claim.

**win_kill** — Use a common calibration-compute ceiling and the same deployment limits. Set the minimum payoff for paying more build compute to **2 percentage points per setting**, a proposed decision threshold. Use simultaneous item-paired intervals over the declared comparisons in both settings.

- **WIN and ship.** A higher-build-cost recipe ships only if its lower accuracy-difference bound exceeds +2 points in **both** settings against every remaining eligible cheaper or equal-cost rival. A cheaper recipe qualifies to ship if its lower bound exceeds −2 points in both settings against the higher-cost option and it clears the required comparison against the current deployment choice. Apply these tests to P73HX1017, P69HG7, Eq. 8, GGA+PW, replay and any eligible third recipe. Keep P73HX1017 as the default if there is no demonstrated replacement. Resolve equivalent deployments by incremental cost.
- **KILL.** Retire a selector’s claim if a cheaper or equal-cost eligible rival rules out its required payoff in either setting. For K4, a resolved absence of an opposite exchange, or the cheaper replay rule selecting the identical plan, also ends the selector claim. An eligible third recipe that clears the comparisons in both settings ships under the same rule. If a cheaper recipe qualifies within the accuracy tolerance in both settings, deploy it and retire the higher-cost recipe’s adoption claim.
- **Inconclusive.** A bound crossing the applicable margin leaves the comparison open. If one setting clears the rule and the other is unresolved, keep the default and record the open comparison. A wide exchange-sign interval or an unverified feasibility check also leaves K4 unresolved. Accuracy known to be worse beyond the tolerance in either setting rules out a shared deployment.

**secondary** — The original counterexample survives the old rule. Suppose K3 masks early-layer errors, the old independent DP moves bits into layers 10–17 in both calibration halves, and it scores 52.0% versus DB7’s 46.7% with a nominal paired interval of \([+0.8,+9.8]\) points. The old reversal and positive-lower-bound clauses both pass even though P73HX1017 is better. In the repaired contest, suppose the within-layer exchange itself passes both sign checks and all packed cost checks. On the same fresh items in each setting it scores 52%/60%, P73HX1017 scores 58%/66%, and the upper bound on the exchange’s difference versus P73HX1017 is −2 points in each setting. The plan is eligible and distinct, and it can beat DB7, but it fails the +2-point lower-bound clause in both settings and meets KILL against the cheaper artifact. If another recipe instead clears both margins against the remaining field, that recipe ships. If replay selects the identical exchange, the cheaper route ships only after the plan qualifies on accuracy. A comparison interval of \([+0.5,+3.5]\) crosses +2 and leaves the higher-cost claim inconclusive.

For mechanism, report response loss, ordinary MSE, packed-state collisions, lag-specific reference resolution, cap hits and finished-answer accuracy. On the frozen head pair, repeat the fork on matched K3-off captures. Test whether the response advantage persists when the ordinary error advantage disappears or changes sign. Common-mode cancellation is exact under the stated additive model, while KV-dependent changes to the two branches can still affect the response. A deployment win therefore establishes the recipe’s value and leaves causal attribution to these secondary reads.

**arithmetic** — Twelve 16K traces, sixteen 512-token forks per trace, 768 heads and three width/reference paths give approximately \(6.79\times10^8\) head transitions or \(1.11\times10^{13}\) element updates for \(128\times128\) states. At the candidate’s projected \(2\times10^9\) updates/s, the replay portion is about 1.55 GPU-hours before capture, packing, checks and comparator replay. With six confirmation traces, an individual one-sided 95% \(t\) bound requires a mean sign separation above \(2.015s/\sqrt6\), about \(0.82s\), where \(s\) is the observed trace-level SD. The smoke estimates this scale and the numerical floor.

At 400 items per setting and 35% discordance, an individual nominal 95% paired half-width is about 5.8 points before simultaneous correction. A six-point gain would need a half-width under four points to clear +2, or about 841 items per setting under that same discordance assumption before correction. Six distinct plans × two settings × 200 items × 16,384 tokens is a worst-case 39.3 million generated tokens, or 54.6 GPU-hours at the projected 200 tokens/s. Additional plans, setup and wider intervals can exhaust the 64 GPU-hour experiment cap. Measure realized generation rate, length and discordance in the first paired block before sizing later looks. The calibration and generation rates, actual exchange and verdict are unverified. The first block can resolve a large gap or an identical deployment, while modest accuracy differences may remain inconclusive.

