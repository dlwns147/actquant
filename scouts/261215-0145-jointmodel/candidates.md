# Candidates (batch 261215-0145-jointmodel; order random; source hidden; after the pre-gate attack and its repair)

## K1
- **title:** Horizon-extrapolated vs short-horizon-with-bias unit costs for the joint KV+state DP, both against the best static cell per cap
- **root_question:** At an equal per-sequence cap (96/128/160 MB) on long-output reasoning, two cost models can drive the E-0128 joint DP: horizon-extrapolated costs (DP-T16K) or short-horizon costs plus the rounding-bias term (DP-T512+μ). Which DP, if either, beats the best static KV×state cell by at least 3 points, and is the cheaper, length-free DP-T512+μ non-inferior to DP-T16K within 2 points?
- **contribution:** If a DP wins, hybrids get one cap-free search (D-103/D-104) driven by a short calibration pass, and the contest says whether that search needs a horizon factor. If DP-T512+μ is non-inferior, allocators only need the bias term μ added to short costs; the horizon extrapolation is dropped. If DP-T16K is superior, allocators must price units at the generation horizon. If both lose to the static cells, per-unit calibration DPs for hybrid long output are retired and static per-cap cells ship.
- **source_type:** bridge (our observation × a paper's account)
- **source:** The same sources as judged; each still changes the question, the rival or the test.
  - E-0121 p1: JNT, the DP with the existing short costs, does not beat K3-fp32. This is the deficit.
  - E-0118 p6: plan rank tracks accuracy only in late windows. This motivates the horizon term.
  - E-0123 p2: the effective state memory is longer than 512 tokens.
  - arXiv:2609.30950: gives the form of the state steady-state term.
  - E-0128 p3: the DP takes 0.08 s, so the contest is a pure swap of cost model.
  - E-0074: ā_h can be read from weights alone.
- **first_pass:** Stage-2 gap 2 (stage-1 entry 3 + lead L2), repaired for the pre-gate attack. DP-T512+μ is now a full arm in the decisive step, with its own selection rule.
- **thesis:** D1 and D-105/D-104: the joint error model as the unit-cost function of one cap-free search.
- **hypothesis:** Unchanged equations.
  - State cost: c_h(c,T) = F_h·[σ²(1−ā^{2T})/(1−ā²) + μ²((1−ā^T)/(1−ā))²].
  - KV cost: c_l(b,T) = F_l·D_l(b)·ρ_l(T).
  - DP-T512+μ evaluates the same formula at T = 512.
  - For slow heads (half-life > 512) the two DPs price the heads differently, so they can pick different plans.
  - Prediction: DP-T16K beats the best static cell by ≥ 3 and beats DP-T512+μ wherever their picks differ, because ā^{512} ≈ 1 under-prices slow heads in the short DP.
- **rival:**
  - **(i) Bias-only / schedule account.** Horizon adds nothing: DP-T512+μ ≈ DP-T16K, and any DP gain over JNT comes from μ. The selection rule below then picks DP-T512+μ, not DP-T16K.
  - **(ii) Static-cell account.** No DP beats the per-cap best of K3-fp32, S20/S30 and K3×S20.
  - **(iii) Cost-metric account.** Both DPs lose, as JNT did.
  - The outcome my WIN excludes under (i): DP-T16K selected while LB(T512μ − T16K) > −2.
- **estimand:**
  - Primary: the pooled paired accuracy difference, selected DP minus per-cap best static arm.
  - Selection quantity: the pooled paired difference DP-T512+μ minus DP-T16K, over the caps where their locked picks differ.
- **poc:**
  - **Step 0** (CPU + ≈1.2 GPU-h; retrospective upper bound per D-009).
    - Run one 2K calibration pass for μ/σ (shared by both DPs).
    - Read ā from weights and take one A0 attention-mass profile (DP-T16K only, ≈0.2 GPU-h).
    - Score both cost models on the 41 E-0118 cells (Spearman, per-cap argmin regret). Stop if both have ρ > −0.7.
    - Run both DPs and lock their picks per cap. At any cap where the two picks are byte-identical plans, the DP contrast is resolved at zero GPU cost and only one DP arm runs.
  - **Step 1:** 120 MATH-train items × 3 seeds on the E125_FQ path, caps 96/128/160. Arms: DP-T16K, DP-T512+μ (where distinct), K3-fp32, S20 (96/128) / S30 (160), K3×S20. This fixes the per-cap best static arm.
  - **Step 2 (decisive):** 550 fresh MATH-train items × 3 seeds (1,650 rows per cap), 3 caps. Arms: DP-T16K, DP-T512+μ (where distinct), best static from Step 1. Scorer finalize87, cap 16,384, cap-hit and loop counts reported.
- **win_kill:**
  - **WIN** for DP d: d − best static ≥ +3.0 pooled, paired 95% LB > 0, no cap below −2.0.
  - **Selection among winning DPs:**
    - If LB(T512μ − T16K) > −2.0, ship DP-T512+μ. It is length-free and its calibration is cheaper by ≈0.2 GPU-h one-time; serve-time cost is identical.
    - Else, if LB(T16K − T512μ) > 0, ship DP-T16K.
    - Else, the DP choice is inconclusive. DP-T512+μ ships provisionally, flagged, and whether horizon matters stays open.
    - If only one DP wins, it ships.
    - If the picks coincide at every cap, one DP ships and horizon is not separable at these caps (reported as such).
  - **KILL:** for each DP, a 95% upper bound below +3.0 against the best static. If both are killed, static per-cap cells ship and per-unit calibration DPs for hybrid long output are retired. An interval crossing +3 is inconclusive.
  - **Step 0 KILL:** both ρ > −0.7 retires the propagation cost model before any GPU contest.
  - **Margins:** 3.0 comes from the per-cap static gaps of 0–5.6 pt. The non-inferiority margin is 2.0 rather than 1.0, because a 1-pt margin needs a pooled SE of ≈0.35 (≈4,500 rows per cap), beyond 64 GPU-h. A 2-pt gap is below the 3-pt gain that changes which recipe ships.
- **secondary:**
  - Δρ on the 41 cells: T16K vs T512+μ (horizon), and μ on vs off (bias).
  - Bound-codec short replay as a check on the schedule account.
  - Which heads the two DPs price differently, against ā_h.
  - Byte splits against JNT (109.05/15.80 MB at 128 MB).
  - None of these is needed for WIN.
- **arithmetic:**
  - **Step 0:** ≈1.2 GPU-h.
  - **Step 1:** up to 15 arm-caps × 0.6–1 GPU-h ≈ 9–15 GPU-h (E-0118 p5 rate, fast path).
  - **Step 2:** up to 3 arms × 3 caps × ≈4.6 GPU-h = 41.4 GPU-h, minus 4.6 for each cap where the DP picks coincide.
  - **Total:** ≤ 52–58 GPU-h, under the 64 GPU-h cap.
  - **Precision:** per-cap paired SE ≈ 2.2 at 360 rows (measured, E-0118 p2–p5) and ≈ 1.0 at 1,650 rows. Pooled over 3 caps, SE ≈ 0.58 and the 95% half-width ≈ 1.13.
  - **Power:** if the two DPs truly tie, P(LB > −2) ≈ 0.93. If a DP truly leads static by 3, P(LB > 0) ≈ 1.0 pooled.
  - **Borrowed:** last512 ρ −0.947 (E-0118 p6); K3-fp32 +18.3 over PK at 96 MB (E-0121 p1, unreviewed probe).

## K2

- **title:** Token-history reversals after accounting for remaining reasoning length
- **root_question:** At the same peak memory and decode position, does the generated history change which KV–state split is best after accounting for how much reasoning the request still needs?
- **contribution:** The original decision was whether the allocator needs the generated trajectory to choose its next split. The consequential rival is an allocator that uses the remaining generation horizon. If that rival explains the reversal, a trajectory-specific model adds no demonstrated value.
- **source_type:** bridge
- **source:** Frontier hybrid row 1 and HybridQuant §4.2 and §6.7 establish the fixed-token propagation account. E-0111 establishes the 144.83 MB reference reservation and retires the tested late-switch policies. E-0118 lines 6 and 11 establish why sharper evidence is needed. Late replay already ranks measured cells well, and SPK minus PK changes sign across output-length bins at 160 MB. The latter is evidence for the rival, although those bins do not measure the remaining horizon of either transplanted block. The published writer–reader precedent establishes that a crossover by itself is insufficient novelty. [HybridQuant](https://arxiv.org/html/2611.38968v1), [writer–reader precedent](https://arxiv.org/html/2612.11997v1), [observations](stage2/observations.md#L6)
- **first_pass:** Stage 1 entry 2. Stage 2 replaced a single-token swap with a crossed replay of generated blocks. The attack exposed a missing variable in that repair, since equal-length blocks can leave different amounts of reasoning unfinished.
- **thesis:** D1 and D-105. Determine whether a joint allocation model needs information from the generated trajectory beyond the remaining horizon.
- **hypothesis:** The strongest repair retains the crossed receiver experiment and adds an independent continuation from **each actual writer block** under one common W4 A0 reference. Measure time to natural thinking closure and retain cap hits as censored outcomes. A horizon-only account predicts a common receiver ordering for histories with the same relevant reference horizon. The trajectory account predicts a reversal even there. The weaker repair matches each pair on the original prompt’s A0 continuation or on the number of tokens left under the hard cap. Those quantities are shared before the writer blocks diverge and cannot measure what either block leaves unfinished. Matching on the tested receiver’s own stopping time would condition on an outcome of the allocation.
- **rival:** Keep the horizon-only account eligible. The published Remaining Count Probe is a low-cost implementation to test first. Reusing its released code avoids recreating the method. Fitting and validating it for W4 Qwen3.5-4B, with late reasoning prefixes and cap hits, still costs reference continuations. The published evaluation excludes unterminated generations, so its reported error cannot certify matching on these units. A separate study shows that changing a single token can change the remaining reasoning length even when the rest of the prefix is held fixed. [Remaining Count Probe §2](https://arxiv.org/html/2607.05316), [first-token intervention](https://arxiv.org/abs/2610.34350)
- **estimand:** The smaller of the two oppositely signed, paired receiver advantages after accounting for the largest reversal compatible with uncertainty in the reference horizon. The original useful margin remains five percentage points in each direction.
- **poc:** The cheapest revival check is the original one-item replay check followed by the fixed 64-request development screen. Reuse the published probe implementation as a predictor, then check it against independent A0 continuations from both actual writer blocks. Freeze the horizon strata before inspecting crossed receiver outcomes. Retain the candidate only if the screen supports both enough overlap for a fresh paired panel and a defensible upper bound on how much unresolved horizon imbalance could explain. A coarse stratum match or an average length match cannot supply that bound. No current result establishes either feasibility condition.
- **win_kill:** **Dropped for this round.** If revived, WIN would require simultaneous lower bounds above +5 pp in both directions after allowing for residual horizon imbalance, with the same peak reservation and an accepted replay path. A common receiver, including a third eligible recipe, that matches the best accuracy within the practical margin on both histories and costs less would be preferred. If a validated horizon-only rule matches the trajectory-dependent choice at lower cost, prefer the horizon-only rule. If either upper bound rules out a five-point reversal, retire the trajectory requirement for the tested pair, cap and window. An interval crossing the margin or an unverified horizon match is inconclusive. The causal test alone would ship no new allocator.
- **secondary:** The attack’s example has its signs reversed relative to the stated frozen orientation. Its +7/+9 pp point effects also do not clear a +5 pp lower-bound rule with a 4.3 pp half-width. A stronger version still breaks the original WIN. Suppose the two eligible writer histories leave different remainders and the state-heavy minus KV-heavy differences are +12 and −12 pp in the frozen orientation. Valid replay and byte checks pass, and both signed lower bounds are about +7.7 pp. A horizon-only allocator could generate exactly that table. Under the repaired rule, those histories fail the horizon comparison. If a noisy probe assigns them to the same stratum, they still fail unless its validation bounds the resulting bias tightly enough. No supplied result provides that bound.
- **arithmetic:** At 556 independent problems and assumed 20% paired discordance, the original simultaneous half-width is about 4.3 pp before matching. A true seven-point reversal would require a half-width below two points to clear the five-point margin, or roughly 2,510 eligible pairs per contrast at that discordance. The 556-pair plan projects 12.7 GPU-h for writer and receiver passes at 1,000 tok/s, before validating horizons. For scale, eight independent reference draws with zero exits from a horizon bin still give a one-sided 95% upper bound of about 31% on that prefix’s exit probability. Getting that bound below 5% with zero exits takes 59 draws. At two histories per problem, 556 problems, and a worst-case 8,192 remaining tokens per draw, that illustrative validation alone projects about 149 GPU-h, before replay setup. This is a conservative example, not a lower bound on every validation design. No measured probe accuracy or eligible-pair count currently supports a cheaper decisive test. A same-model screen showing stable, overlapping reference horizons and enough paired precision would revive K2.

## K3
- **title:** 16-bit stochastic-rounding protection vs the best fp32-head state plan at each cap, each at the incumbent's own byte budget
- **root_question:** On a W4 hybrid under a per-sequence memory cap, take the best fp32-head state plan at that cap (S20 or S30, chosen on the fast path) and re-spend its state bytes on 16-bit stochastic-rounding (SR) heads with the same knapsack. Does that beat the plan by at least 3 accuracy points on long-output reasoning, or is fp32 protection still required?
- **contribution:** If SR16 wins, allocators price protected recurrent heads at 16-bit SR. Under the same state budget they protect many more heads; at 30 MB, all 768 heads fit in bf16 (ALL16 is 26.79 MB). The claim that "the state is the costlier memory per MB" (E-0100) must then be re-measured with unbiased rounding. If SR16 loses to the per-cap best fp32-head plan, 16-bit state options leave the joint menu for 4B, and Lost in Rounding's fix stays a bf16-vs-fp32 result with no use under a joint cap.
- **source_type:** bridge (our observation × a paper's account)
- **source:**
  - **E-0118 p3:** ALL16 scores 5.8/5.6 below S20 at 128/160 MB. This is the measured deficit.
  - **arXiv:2611.12127:** same-width SR fixes bf16 state on Qwen3.5-9B. This supplies the mechanism and the candidate.
  - **E-0118 p2/p5:** per-cap incumbents. At 128 MB, S20 79.4 vs S30 78.9. At 160 MB, S30 83.1 vs S20 80.8.
  - **arXiv:2610.15139 + 2611.38968 §7.3:** SR helps at 16 bits but hurts at 4 bits, so SR is applied only to the 16-bit heads.
  - **E-0125:** a path change shifts accuracy (−1.9 ± 2.3), so every arm is re-run on the fast path.
- **first_pass:** Stage-2 gap 1, repaired for the pre-gate attack. The incumbent is now the best fp32-head plan per cap on the fast path. The challenger spends that incumbent's own budget. Head counts come from the knapsack, replacing the stage-2 figure of "38 heads", which ignored that upgrading a GGA+PW head to bf16 costs only the difference in bytes.
- **thesis:** D1 / D-105. Is the 16-bit state term bias-dominated (μ²/(1−ā)²) or resolution-dominated (σ²/(1−ā²))? It is read through the contest at each cap.
- **hypothesis:**
  - **Mechanism.** Round-to-nearest (RN) on slowly decaying heads drops small updates. That leaves a bias which accumulates as μ/(1−ā), while unbiased noise grows only as σ/√(1−ā²). SR removes the bias at zero bytes.
  - **Arm design.** At each cap, the E-0118 knapsack is offered bf16-SR instead of fp32 as the protection option, under the incumbent's exact state budget.
    - 20 MB → SB20-SR16: many more protected heads than 19.
    - 30 MB → SB30-SR16: about ALL16-SR plus about 3.2 MB of fp32 heads.
    - Exact counts are computed on CPU before slice 1.
  - **Prediction.** The SR16 arm beats the per-cap incumbent by at least 3 points. The same plan with RN (SBx-RN16) scores at or below the incumbent.
- **rival:**
  - **Resolution account** (GGA / PACE / HybridQuant): bf16's 7-bit mantissa loses resolution on slow heads, and rounding is irrelevant. Predicts SBx-SR16 ≈ SBx-RN16 ≤ incumbent, which is KILL.
  - **Breadth account:** more protected heads win whatever the rounding. Then RN16 ties SR16, and the selection clause ships RN16.
  - **Incumbent-choice account** (the attack): S30 already wins at 160 MB by spending more bytes on state. It is now the incumbent at 160 MB if the fast path confirms it, and the challenger there spends S30's budget.
- **estimand:** The paired accuracy difference between the SR16 version of the per-cap incumbent and the incumbent itself, pooled over 128 and 160 MB. Each cap is also reported separately.
- **poc:**
  - **Step 0 (CPU):** knapsack head plans for SB20-SR16 / SB30-SR16 and their RN16 twins. Byte ledger check against the cap.
  - **Slice 1:**
    - 120 E-0118 dev items × 3 seeds on the E125_FQ path, caps 128 and 160.
    - Arms: S20, S30, SB20-SR16, SB30-SR16.
    - Integer-hash SR in the in-place state write-back. One-item smoke and known-answer check first.
    - Lock the incumbent per cap as the better of S20 and S30 on this path. Lock the challenger as that incumbent's SR16 version.
    - Stop the study if challenger − incumbent < −2 at both caps.
  - **Decisive slice:**
    - 550 fresh MATH-train items × 3 seeds (1,650 rows per cap).
    - Per cap: incumbent, its SR16 version, its RN16 version.
    - Scorer finalize87, cap 16,384, cap-hit and loop counts reported.
- **win_kill:**
  - **WIN** (all three must hold):
    - pooled (SR16 version − per-cap incumbent) ≥ +3.0;
    - paired 95% lower bound > 0;
    - each cap's point estimate ≥ +1.0.
  - **Per-cap shipping:** SR16 ships at a cap only if WIN holds and that cap's point estimate is ≥ +1.0. Otherwise that cap keeps its incumbent (for example S30 at 160). If RN16 is within 1.0 of SR16 at a cap, RN16 ships there, since it needs no SR kernel.
  - **KILL:** the 95% upper bound of the pooled (best 16-bit version − incumbent) is below +3.0. fp32 protection stays, and 16-bit state options are dropped from the 4B menu.
  - **Inconclusive:** an interval that crosses +3, reported as such.
  - **Basis for 3.0:** about half the ALL16 − S20 gap, and larger than the S20 vs S30 gaps per cap (0.5 / 2.3), so a smaller gain does not change the per-cap ranking.
- **secondary:**
  - Per-head bias/std ratio of state error against ā_h, under RN vs SR.
  - SR16 − RN16 per cap as the bias read.
  - Split of the differences into cap hits vs loops.
  - Zero-byte dither (2609.39185) noted as a cheaper candidate, not tested.
- **arithmetic:**
  - **Bytes:** the state budget per arm equals the incumbent's (20 or 30 MB), and KV gets the rest of the cap in every arm. One fp32 head ≈ 65.5 KB, one bf16 head ≈ 32.8 KB, ALL16 = 26.79 MB for 768 heads with the pure-write (PW) queue.
  - **Precision:** paired SE is about 2.2 at 360 rows (E-0118) and about 1.0 per cap at 1,650 rows. Pooled SE ≈ 0.7, so the 95% half-width is about 1.4.
  - **GPU-h:**

    | Step | Arm-caps | GPU-h each | GPU-h |
    |---|---|---|---|
    | Slice 1 | 8 | ≈0.8 | ≈6.4 |
    | Decisive | 6 | ≈4.6 | ≈27.6 |
    | **Total** | | | **≈34 (< 64)** |

  - **Borrowed:** +14.8 pt from Lost in Rounding (9B, bf16 state alone, no KV quantization). It is not assumed to transfer in size.
