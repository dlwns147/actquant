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


