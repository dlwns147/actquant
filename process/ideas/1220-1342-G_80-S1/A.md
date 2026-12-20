## A1
- name: Exit-hazard band multipliers on own-error head prices (gated on E-0176)
- cause: C1: score is lost through failure to stop (HX1017 cap cut = 105%/99% of its gain over DB7; hazard ratio 1.50 codec-invariant, DB7+quad cap predicted 29.6% vs 28.71% observed; DeepScaleR 1.40), which Eq. 8's mean-token-loss adjoint does not price
- objective: minimise sum_h m_b(h)*e_h(w_h) s.t. bytes <= 6,998,368 incl. metadata; e_h(w) = quad readout error of head h relative to fp32, others at plan pi; m_b = [ln H(pi+_b) - ln H(pi)] / sum_{h in b}[e_h(w_h^pi) - e_h(w_h^pi+)], H = -ln(missing-exit fraction) on 512 DeepScaleR x 2 seeds, pi+_b = band b (3 GDN layers) one menu step wider
- changed_choice: 1) measure e_h(w) for all heads and widths at pi=HX1017 under quad; 2) run 9 free-generation cells (pi and 8 widened bands); 3) compute m_b; 4) solve the knapsack per head; 5) freeze plan and price ordering; 6) score only if E-0176 shows fp32 state lowers caps
- incumbent_choice: Eq. 8 DP picks DB7 (cost 1.868 vs HX1017 5.385); the bar plan is HX1017 + quad
- example: existing: Eq. 8 ranks DB7 below HX1017 at 0.35x -> DB7; this: hazard-weighted price ranks HX1017 <= 0.9x DB7 and moves bytes into layers 10-17 when m_(4-6)/m_(1-2) exceeds Eq. 8's per-byte ratio
- predicted: +3.6 +- 1.7 MATH / +3.3 +- 1.3 Zebra pp over HX1017+quad on reserved 441/546 x 2 seeds (hazard x1.15: caps 12.3% vs 16.13%, 8.9% vs 12.27%)
- rival_predicts: if C1 is wrong: 0 +- 1.7 / 0 +- 1.3 (plan near HX1017); Eq. 8 DP + quad (DB7+quad) 68.4 / 70.7 measured on the dev set
- falsifier: E-0176 fp32 state does not lower caps (withdraw unscored); held-out 256-prompt DeepScaleR exit hazard not above HX1017 by 1 SE; fewer than 4 of 8 bands resolved at 2 SE; paired MATH lower 95% bound <= 0 or a resolved Zebra loss
- control: same DP with m_b = 1 (own error only), predicted 68 +- 3 / 71 +- 3 if the cause holds and equal to the remedy if not
- nearest_method: RTAQ (arXiv 2611.37751): keeps frequently used MoE experts at high precision against non-termination; this prices recurrent-state head widths by a measured per-band change in exit hazard
- cost: reuse select169 harness and E-0167 DP; about 2 GPU-h e-replay + 15 GPU-h hazard cells + 18 GPU-h scoring = about 35 GPU-h; run time: same bytes and quad codec, 2,456 tok/s

## A2
- name: Plan-conditioned replay band multipliers (fixed point)
- cause: C2: Eq. 8 prices heads with all other heads clean; error from layers 10-17 is amplified by narrow drifting layers 16-22; whole-plan replay ranks HX1017-type above DB7 (1.14) where Eq. 8 gives 0.35
- objective: same knapsack with m_b = [D(pi+_b) - D(pi)] / sum_{h in b}[e_h(w_h^pi) - e_h(w_h^pi+)], D = E-0155 whole-plan replay distance (K3 on, 24 long traces, quad), recomputed at each new plan
- changed_choice: 1) pi0 = HX1017; 2) 9 replay cells; 3) m_b, knapsack -> pi1; 4) repeat once; 5) freeze; 6) score
- incumbent_choice: Eq. 8 DP -> DB7; bar HX1017 + quad
- example: existing -> DB7 (Eq. 8 0.35x HX1017); this -> price(HX1017)/price(DB7) <= 0.9, widening layers 10-17 heads
- predicted: +1.5 +- 1.7 MATH / +1.0 +- 1.3 Zebra pp over HX1017+quad (replay Spearman only 0.715, E-0155)
- rival_predicts: if C2 is wrong: band-widening changes D in the same order Eq. 8 gives, so the plan goes back toward DB7: about -9 / -15 pp (DB7+quad gap)
- falsifier: downstream-clean (layers 18-23 fp32) DB7/HX1017-type replay ratio stays >= 1.1; frozen plan's held-out replay distance not below HX1017's; paired MATH lower bound <= 0
- control: same DP with m_b = 1
- nearest_method: GGA Eq. 8 (arXiv 2610.39931): DP over per-head adjoint-weighted residuals in isolation; this measures per-band marginal replay damage with the rest of the plan quantized and re-solves to a fixed point
- cost: E-0155 replay harness + E-0167 DP; about 10 GPU-h replay + 12 GPU-h scoring; run time same as incumbent
