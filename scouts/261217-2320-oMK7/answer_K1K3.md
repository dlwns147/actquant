Both candidates survive in repaired form. The attacks were right on both counts, so I changed the contest for K1 and the proposition itself for K3.

- **K1.** "State costs must depend on the KV codec" holds whether the cause is the KV write path or the baseline attention read, so a causal test of masking cannot be the deciding contrast. I recast K1 as a method contest: Eq. 8 computed on the deployed K3 path against the clean Eq. 8 allocator. The cause moves to `secondary`, where a write-blocking intervention tells the two accounts apart.
- **K3.** The attack found a real error in the proposition: when an update moves a group's max or min, the scale changes and every interior code re-decodes. That puts error on coordinates that received no update. The proposition now carries a scale-move term and a bound tied to the group's extreme-element updates, and it must hold element by element as well as in aggregate.

## K1
- **title:** State costs priced at the deployed K3 operating point vs at a clean reference: a contest between the two Eq. 8 allocators at 7 MB.
- **root_question:** At K3 KV and equal state bytes, does an Eq. 8 state cost computed with K3 KV in the forward and backward pass pick a better state plan than the clean Eq. 8 cost now used? Decision: the cost recipe for the state DP and the joint plan. Smallest difference that matters: +3 pt MATH accuracy at 7 MB.
- **contribution:** If it wins, the published state allocators (GGA Eq. 8, 2609.30950 Gramian, 2612.12939 window-corrected Fisher, all priced at a clean reference) are miscalibrated in a hybrid once KV is quantized. In that case state costs should be computed on the deployed KV path, at no extra calibration cost. If it loses, clean pricing stays, and the p73 factor is a harness effect with no allocation value at this budget.
- **source_type:** bridge (our observation x a paper's account)
- **source:**
  - **p73.** With K3 on, state costs in layers 0-11 shrink to ×0.15-0.30 while layers 12-23 stay unchanged. The plan priced with KV on (HG7) beats DB7 by +6.9, +8.1 and +8.3 pt over three seed sets. Without this there is no reason to expect a different plan.
  - **2609.30950 and 2612.12939.** Both price at a clean reference with independent contributions. They are the incumbent account; without them there is no field claim.
  - **E-0069/E-0070.** 66-80% of a layer-0 state error's tail is carried by KV rows. This is used only in `secondary`, to set up the write-vs-read split; removing it changes the secondary read, not the contest.
  - **Dropped.** 2612.20573 and 2609.04434 are now decoration for the contest (they bear only on the cause).
- **first_pass:** K1 from stage 2, recast as a method contest after the pre-gate attack. The attack showed that an operating-point read effect satisfies every MASKING clause. Both causes, and also JSD saturation if it holds in the Eq. 8 currency, point to the same action (price at K3), so the cause cannot be the decision.
- **thesis:** G-80/G-81 state cost model; feeds the D-141 joint plan.
- **hypothesis:**
  - **Principle.** A first-order cost is valid only around the point where errors are actually added. At K3 the attention reads and the downstream sensitivity of a state error in layers 0-11 differ from the clean model's (p73: ×0.15-0.30), so clean Eq. 8 overprices early heads and underprices late ones.
  - **Method (OP-Eq8).** The same GGA Eq. 8 calibration (32 × 2,048 WikiText windows, adjoint through the recurrence), but the forward pass uses K3 fake-quantized KV at the codec's exact values. The backward pass uses the straight-through estimator through the KV quantizer, so cost is the same as Eq. 8. Plans come from the same head DP, menu {2,3,4,6,8} and bytes.
  - **Prediction.** OP-Eq8 moves bits from layers 0-11 to 12-23. HG7 did this (layer 0 5.1 → 4.0 bits, layers 11-15 +0.5 bit) and gained +7-8 pt.
- **rival:**
  - **Strongest eligible recipe at matched cost:** clean Eq. 8 head DP (DB7: 46.7 / 44.8 / 45.4 over three seed sets).
  - **Calibration-noise rival.** A plan from any re-drawn calibration can move accuracy ±3-4 pt: G_wiki_s1 differs from DG82 in only 2 of 96 groups yet scores −2.7 / −4.0. So an OP-Eq8 "win" could come from a different calibration draw rather than from the K3 operating point.
  - **Outcome that selects the incumbent:** OP-Eq8 beats DB7 on one calibration sample but not on the second, or loses to clean Eq. 8 drawn on the other sample.
- **estimand:** Paired MATH accuracy difference, OP-Eq8 minus clean Eq. 8, at 7 MB and K3, averaged over two calibration samples.
- **poc:**
  - **Units:** MATH p12 dev, 120 items × 8 seeds (sets 6-9 and 10-13) in matched 480-row jobs, p52 pipeline, W4 + K3, 7.00 MB state, cap 16,384.
  - **Arms:** {OP-Eq8, clean Eq. 8} × calibration samples {wiki_s0, wiki_s1}. 4 plans × 2 seed sets = 8 jobs, plus a 9.09 MB guard for the two s0 plans (2 jobs).
  - **Scorer:** finalize87.
  - **Calibration:** 4 fwd+bwd passes, minutes each.
  - **Smallest slice first:** build the plans, then a CPU check that OP-Eq8 changes at least 20% of head widths against clean. If it does not, stop at 0 GPU-h.
- **win_kill:**
  - **WIN (ship OP-Eq8 as the state cost in the DP and joint plan):** averaged over both calibration samples, OP-Eq8 − clean ≥ +3.0 pt with a paired 95% interval excluding 0. The sign is positive within each calibration sample on both seed sets. At 9.09 MB the loss is no worse than −1 SE.
  - **KILL (retire operating-point pricing for state at K3 and 7 MB):** the upper bound of the averaged interval is below +3.
  - **Inconclusive:** the interval crosses +3 and excludes neither outcome. Clean Eq. 8 stays as the cheaper default, since it needs no fake-quant forward pass.
  - **If the width-change check fails (< 20% of heads differ):** OP-Eq8 and clean Eq. 8 are practically the same recipe, and clean ships.
  - **Other recipes:** the GGA+PW rule is already −16..−24 pt at 7 MB and is not eligible to win. HG-type group costs are excluded by G-62.
  - **Counterexample check.** Suppose calibration noise is the cause: OP-Eq8 on s0 beats clean on s0 by +5, but on s1 it is −1. The averaged difference is +2 (< 3), and the per-sample sign clause fails, so WIN does not fire.
- **secondary:**
  - **Cause read** (8-10 GPU-h, p69 currency, 96 heads × widths {2,4}), using the attacker's write-blocking intervention. Within each background (none, K3, K2), overwrite every KV row written while the state error is live with the row from that background's paired run without the state error.
    - If the early-layer shrink persists with writes blocked, the read operating point carries it.
    - If the K3-vs-clean interaction disappears while the direct response stays measurable, write-mediated masking carries it.
    - An equal-JSD late-MLP background, with KL as well as JSD, tests saturation.
  - **Why it matters if OP-Eq8 wins:** under write-mediation, the straight-through backward pass cannot see the masking, because the quantizer erases small state-induced KV changes. A finite-difference transmission term would then be the next contest.
- **arithmetic:**
  - **Accuracy:** 10 jobs × about 1.5 GPU-h ≈ 15 GPU-h. This is a planning figure from p52 / p62 job sizes, not a measured rate. Calibration < 0.5 GPU-h; cause read 8-10 GPU-h; total ≤ 26 GPU-h.
  - **Precision:** paired SE about 1.3 pt per 8-seed contrast (p58 pooled ±1.24); averaging two calibration samples gives about 1.0. A +3 pt margin is resolvable at about 3 SE.
  - **Borrowed effects:** HG7 − DB7 +6.9..+8.3 (a different recipe that bundles group costs, stride 16, K3 and bf16; not the expected effect); calibration-sample spread −2.7..−4.0 (p40/p41, DG82 vs G_wiki_s1).

## K3
- **title:** Decay-equivariant re-rounding with a scale-move term: deployed state error is small per step but coherent.
- **root_question:** Under per-token re-rounding with an affine per-group scale and one scalar decay per head, is each step's deployed residual bounded element by element by min(|u_ij| + |c_ij|·|δΔ_t|, Δ'/2)? Here u is the merged delta update, c_ij the stored integer code, and δΔ_t the grid-step change caused by updates to the group's extreme elements. If so, the absolute state cost (its currency factor against KV) and the per-head knee width can be computed from one reference pass instead of fitted.
- **contribution:** A proved two-term state-cost model:
  - lost or rounded updates on the updated coordinates;
  - a coherent scale-move term on every coordinate, driven only by updates to the group's extreme elements.

  It reconciles a small per-step residual (130-270x below one-step prices) with large coherence (g_T up to 86x). It also replaces the fresh Δ²/12-per-rounding term used by STEPQuant, PACE, the Gramian model and lht1.
- **source_type:** bridge (our observation x a paper's account)
- **source:** Unchanged from the candidate (E-0139 p1, p61, p29, E-0143, p57; 2610.15709 §3; STEPQuant / PACE / 2609.30950; p54 / p60). The attack adds the scale-move case. The search found 2612.05140, which notes that group error depends on the group max. That only states the dependency; it gives no requantization bound.
- **first_pass:** K3, repaired after the pre-gate attack: the old elementwise bound was false whenever an update moves the max or min. Still revisits CAK; what is new since then is unchanged (p60, p61, E-0139, E-0143).
- **thesis:** G-32/G-80 state cost model (deliverable: math); the D-141 joint-plan currency.
- **hypothesis:** Proposition (repaired).
  - **Setup.** A1: the group scale is Δ = (max − min)/(2^b − 1) and the zero point is the min, recomputed at each merge. Both are stored in fp16 with relative rounding δ_s ≤ 2^-11. A2: one merged delta update u_t per step (8 steps late under PW).
  - **Step 1, decay is error-free.** Scalar decay maps grid points to grid points, Q(aŜ) = aŜ, up to δ_s.
  - **Step 2, the merge.** The range changes by at most |u_max| + |u_min|, where u_max and u_min are the updates to the max and min elements. So |δΔ_t| ≤ (|u_max| + |u_min|)/(2^b − 1).
  - **Step 3, interior codes.** Re-decoding interior codes c_ij ∈ [0, 2^b − 1] moves each value by c_ij·δΔ_t plus a zero-point shift, which is at most |u_ext| := |u_max| + |u_min|. So |R_t,ij| ≤ min(|u_ij| + |u_ext,g| + c_ij·δ_s·Δ, Δ'/2) for every element.
  - **Step 4, which residual each coordinate gets.** Lost coordinates get R = −u. Coordinates with zero update get only the scale-move term, which is coherent across steps as long as the group's extremes keep drifting in one direction. This is the attacker's case, and it now satisfies the bound.
  - **Energy:** E‖R_t‖² ≈ Σ_ij min((|u_ij| + |c_ij·δΔ_t|)², Δ²/12) + δ_s term.
  - **Predictions:**
    - P1: the one-step/replay price ratio follows from this energy, 10²-10³ when |u| ≪ Δ.
    - P2: small per-step residual and g_T ≥ 1 at the same time.
    - P3: a knee at Δ_b ≈ 2·max(|u_h|, |u_ext,h|).
    - P4 (new): the scale-move share of residual energy rises in groups whose extreme elements are written often.
- **rival:**
  - (a) Cancellation: full-size, anti-correlated injections.
  - (b) Independent fresh injections (STEPQuant / PACE / Gramian / lht1): ‖R_t‖² ≈ NΔ²/12.
  - (c) fp16 scale rounding dominates: each re-rounding shifts all codes by c·Δ·δ_s, a coherent drift with no update dependence. This would predict a residual that does not scale with u, and it fails the u-dependence check below.
  - (d) A measured alternative needing no model: direct stride-1 deployed replay costs per head (the p61 protocol). It is the qualified recipe if it is cheap enough.
- **estimand:**
  - Per element: the fraction of residuals that violate the bound.
  - Per head: log(predicted / measured) deployed cost, ‖R_t‖²/(NΔ²/12), g_T, and the energy shares of the update, scale-move and δ_s terms.
- **poc:** Math component: a proof review of the repaired proposition. Assumption checks:
  - (i) **Codec read (CPU):** confirm the max/min affine form, recomputation at each merge, pivot handling and δ_s.
  - (ii) **Deployed replay on the E-0139 units** (widths 2/3/4/6/8, one pass per width, about 0.5 GPU-h). Log u, R, codes and Δ per step.
  - (iii) **The attacker's fixed-grid replay** on the same tensors: hold the grid at its decay-scaled previous value and pass the extremes through exactly. Mine predicts the residual on zero-update coordinates disappears, leaving residual only where u ≠ 0. Rival (c) predicts the residual remains. About 0.2 GPU-h.
  - (iv) **Knee check** on the p61 per-group costs.
  - Wall clock under 4 h.
- **win_kill:** Math component, no contest. Adopted as the state-cost term only if all of the following hold:
  - the review finds the proof valid;
  - ≥ 99% of elements satisfy the bound;
  - per-head predicted/measured cost has median |log| ≤ log 2 and ≥ 80% of heads within 3x, while the fresh-injection form misses by ≥ 10x;
  - ‖R_t‖²/(NΔ²/12) ≤ 0.1 and median g_T ≥ 1;
  - in the fixed-grid replay, the residual on zero-update coordinates falls by ≥ 90%.

  After WIN, the joint DP takes the state's currency factor from the proposition instead of the fitted α or scaled Eq. 8 fill-ins (p62/p65), and the menu keeps each head at or above its knee width b*_h.

  Against rival (d): if a direct stride-1 replay of all 768 heads × 5 widths costs less than the proposition's single reference pass plus checks, which is not the case per the p61/p62 coverage of 48 groups, the measurement ships instead. Otherwise the proposition ships as the cheap predictor, checked against the subset that was measured.

  KILL outcomes:
  - Bound violated on > 1% of elements, or zero-update residual survives with the grid fixed: rival (c) or another write path is acting; record a boundary and keep the fitted α.
  - Large ‖R_t‖ with g_T ≪ 1: cancellation holds; lht1's fresh-injection form stays.

  Counterexample check (rival (c) true, WIN still firing?): the fp16 drift gives zero-update residuals that survive the fixed-grid replay, so the ≥ 90% clause fails and WIN cannot fire.
- **secondary:**
  - Whether knee heads with b* ≥ 6 are the ones the 6/8-bit menu rescues at 7 MB (p54).
  - Whether the four E-0142 diverging heads have a large scale-move share (scale feedback).
  - Lost-element share vs decay.
- **arithmetic:**
  - **Cost:** replay plus fixed-grid replay about 0.7 GPU-h; the rest is CPU.
  - **Borrowed effects:** one-step/replay 130-270x (E-0139 p1); Eq. 8 overestimate 10-25x (p61); g_T up to 86x (2610.15709, a different model and codec, no buffer).
  - **Determinism:** replays are bit-exact (p25), so the tolerances measure model error, not noise.

```repair
repair:
- {id: "K1", answers: ["operating-point read effect satisfies every MASKING clause without KV-write transmission -> cause moved to secondary with the attacker's write-blocking intervention; the decision becomes a method contest (OP-Eq8 vs clean Eq. 8), and both causes select the same action", "concrete numbers 0.25/0.09/0.98/0.97 pass all clauses -> no causal clause left in win_kill; WIN is paired accuracy at matched bytes and cost", "separating intervention (overwrite live-window rows with background's paired no-error rows) -> adopted in secondary", "implicit calibration-noise rival -> two calibration samples per arm, per-sample sign clause"], changed: "test: causal ratio battery -> method contest at 7 MB (OP-Eq8 vs clean Eq. 8, 2 calibration samples × 8 seeds, 9.09 MB guard); mechanism: masking is now one of two secondary reads (write-mediated vs read operating point)", dropped: ""}
- {id: "K3", answers: ["a merged update moves the scale-setting max, so interior codes with u=0 get coherent residuals and the elementwise bound breaks -> scale-move term added: |R_ij| ≤ min(|u_ij| + |u_ext,g| + c_ij·δ_s·Δ, Δ'/2), derived from δΔ ≤ (|u_max|+|u_min|)/(2^b−1)", "aggregate agreement could hide elementwise failure -> new clause: ≥ 99% of elements satisfy the bound", "separating intervention (fixed-grid replay) -> adopted as check (iii) with a ≥ 90% zero-update residual drop clause, which also excludes the fp16-scale-drift rival"], changed: "mechanism: two-term proposition (update loss + extreme-update scale move + δ_s); new prediction P4; added rival (d), direct stride-1 measurement, with a cost rule for which ships", dropped: ""}
```

```searches
searches:
- {query: "requantization error group scale change max element affine quantization repeated rounding state cache interior codes drift", where: "web", hits: ["arXiv:2612.05140 Fixed-Point Smoothing for Group-Wise Quantization", "arXiv:2601.19026 Is Finer Better? The Limits of Microscaling Formats", "US 6775325 / US 5629736 (requantization drift with feedback in video transcoding)"], open: "no bound on interior-code residual under scale moves in repeatedly requantized recurrent state; transcoding patents treat drift but not recurrent decay or lost updates"}
refs:
- {id: "arXiv:2612.05140", title: "Fixed-Point Smoothing for Group-Wise Quantization", url: "https://arxiv.org/pdf/2612.05140", checked: "2026-12-17"}
- {id: "arXiv:2601.19026", title: "Is Finer Better? The Limits of Microscaling Formats in Large Language Models", url: "https://arxiv.org/html/2601.19026v1", checked: "2026-12-17"}
papers: []
```

**Not verified:**
- **Codec form (K3 assumption A1):** whether the GGA+PW codec's scale and zero point really follow the max/min form and are recomputed at each merge. Check (i) reads the code to confirm it.
- **Run cost (K1):** about 1.5 GPU-h per 480-row job is a planning estimate, not a measured rate.
- **Same-path OP-Eq8:** I have not confirmed that the Eq. 8 calibration code (StateQuant `gga.py`) accepts a fake-quantized KV forward with a straight-through backward pass. If it doesn't, one code change is needed before the plans can be built.

Sources:
- [Fixed-Point Smoothing for Group-Wise Quantization (arXiv:2612.05140)](https://arxiv.org/pdf/2612.05140)
- [Is Finer Better? The Limits of Microscaling Formats (arXiv:2601.19026)](https://arxiv.org/html/2601.19026v1)
- [US 6775325](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6775325)
- [US 5629736](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/5629736)
