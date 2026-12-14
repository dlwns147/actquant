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

```repair
repair:
- {id: "K1", answers: ["DP-T512+μ missing from the decisive step -> Step 2 now runs DP-T512+μ as a full arm at every cap where its locked pick differs from DP-T16K", "SE 2.2 at Step 1 cannot judge a 1-pt tie -> the tie is judged only in Step 2 (pooled SE ≈0.58), with non-inferiority margin 2.0; a 1-pt margin needs ≈4,500 rows per cap, beyond 64 GPU-h, so it is stated and not attempted", "no evidence the short DP with μ loses -> rival (i) now selects DP-T512+μ whenever LB(T512μ − T16K) > −2; DP-T16K ships only if it is superior (LB > 0)", "cheaper calibration should win ties -> the calibration costs are priced (shared μ/σ pass; DP-T16K adds ≈0.2 GPU-h one-time; identical serve cost), and ties go to DP-T512+μ as length-free and cheaper", "budget 54.8-60.8 GPU-h -> ≤52-58 GPU-h, because identical DP picks are resolved at Step 0 without GPU"], changed: "test: three-arm decisive step with an explicit superiority / non-inferiority selection between the two DPs, and a zero-cost resolution where their picks coincide; mechanism and equations unchanged", dropped: ""}
```

```searches
searches: []
refs: []
papers: []
```
I ran no new searches. The repair adds no new component, only an arm and a selection rule.
