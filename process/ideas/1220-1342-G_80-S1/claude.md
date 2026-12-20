No first-trial files (`before.md`, `result.md`) are in this folder, so I wrote two remedies. They share the head-level error term and the solver. They differ in what tells each layer how much its error costs: for remedy A it is how the layer's width changes how often free generations stop; for remedy B it is how much the error grows once it passes through the narrow layers downstream. I checked both against `tried.md`.

## Shared parts

- **Own error.** For each head h at width w, e_h(w) is the head's readout error relative to fp32. It is the sum over t of ‖(Ŝ_{h,t}(w) − S_{h,t})ᵀq_{h,t}‖², divided by the sum of ‖S_{h,t}ᵀq_{h,t}‖². Measure it under quad on 24 fixed DeepScaleR traces (not benchmark items), stride 16, with every other head at the current plan π. There are no gradients anywhere, because the goal card drops gradient costs as our method.
- **Bands.** A band is 3 consecutive GDN layers, giving 8 bands. Bands are used only to measure the price. Widths are still chosen per head, from {2,3,4,6,8}.
- **Plan π⁺_b.** This is π with every head in band b moved up one menu step; heads already at 8 stay at 8. It is a measurement probe and is not held to the byte cap.
- **Solver.** A multiple-choice knapsack minimises Σ_h m_{b(h)}·e_h(w_h) at 6,998,368 B, counting seed and counter metadata (the E-0167 DP code with the E-0170 ledger). The multiplier is m_b = Δ_b / Σ_{h∈b}[e_h(w^π_h) − e_h(w^{π⁺}_h)].
- **Reduction check.** With m_b ≡ 1 the method becomes the plain own-error DP, which is the control. Replacing e and m by the isolated adjoint residual gives GGA Eq. 8.

## Remedy A: price each layer by how it changes the stopping rate in free generation

- **What it fixes.** Eq. 8 weights each head by the average token loss. The score is lost through failure to stop: HX1017's cap reduction is 105% of its MATH gain and 99% of its ZebraLogic gain. The hazard ratio holds across codecs (1.50 under nearest predicts DB7+quad caps of 29.6%; observed 28.71%). It also shows up without benchmark items: 1.40 on DeepScaleR.
- **Δ_b** = ln H(π⁺_b) − ln H(π), where H = −ln(fraction with no `</think>`) on 512 DeepScaleR prompts × 2 seeds, 16,384 tokens, empty history, quad, K3. This uses the E-0169 select169 harness. Start from π = HX1017. That is 9 generation cells (π and 8 widened bands), one round.
- **Gate (G-106).** Prices can be built now. Scoring waits until E-0176 shows that restoring fp32 state under K3 lowers the cap share. If it does not, A is withdrawn unscored.
- **Against `tried.md`:**
  - It answers the removed "Generated-history head prices" idea. It fits 9 band cells instead of 768 noisy head contrasts, which also answers vsp1's noise objection, and its forecast is now set against HX1017+quad.
  - It needs no forks, which E-0174 projected at ≥164 GPU-h.
- **Worked case.**
  - Eq. 8 picks DB7: cost 1.868 against 5.385 for HX1017.
  - With A's prices, HX1017 should price at ≤ 0.9× DB7, since its hazard is 1.40× higher. The DP should then move bytes into bands 4–6 (layers 10–17) whenever m_{4–6}/m_{1–2} is larger than the ratio of Eq. 8 prices per byte.
  - This ordering is frozen before any scoring.
- **Predicted score.** Suppose the plan raises the hazard to 1.15× HX1017's, half of the 1.40 step.
  - MATH caps: exp(−1.824·1.15) = 12.3% against 16.13%, so +3.8 pp of caps, ×0.93 finished accuracy ≈ **+3.6 ± 1.7 pp**.
  - ZebraLogic caps: exp(−2.098·1.15) = 8.9% against 12.27%, ×0.98 ≈ **+3.3 ± 1.3 pp**.
  - Both are paired differences against HX1017+quad on E-0172's reserved 441 MATH + 546 ZebraLogic items, 2 seeds.
- **Cost.**
  - Measuring e: about 2 GPU-h.
  - 9 cells × about 14.7M tokens at 2,456 tok/s: about 15 GPU-h.
  - Scoring 3 arms: about 18 GPU-h.
  - Total about 35 GPU-h.
  - Run time: same bytes and same quad codec, so 2,456 tok/s like the incumbent.

## Remedy B: price each layer with the rest of the plan quantized

- **What it fixes.** Eq. 8 prices each head with every other head clean. Error written in layers 10–17 feeds the narrow, drifting layers 16–22. Whole-plan replay orders HX1017-type plans ahead of DB7 (ratio 1.14), where Eq. 8 has them at 1/2.88.
- **Δ_b** = D(π⁺_b) − D(π), where D is the E-0155 whole-plan replay distance (K3 on, 24 long traces, not benchmark items). Start from HX1017, re-solve, and run 2 rounds of this fixed point.
- **Against B1** (+1.4/+1.7 on nearest): B1 priced single exchanges whose effect (about 1e-5) sat inside noise of ±4e-5. Widening a whole band moves D by about 100× more, and here prices depend on the current plan.
- **Worked case.** Same as remedy A: price(HX1017)/price(DB7) is predicted ≤ 0.9; Eq. 8 has 2.88.
- **Predicted score:** +1.5 ± 1.7 / +1.0 ± 1.3 pp. Replay's Spearman is only 0.715, so the plan will probably land near HX1017.
- **Cost:** about 10 GPU-h of replay plus about 12 GPU-h of scoring. Run time is the same as the incumbent.

## Nearest published method

RTAQ ([arXiv 2611.37751](https://arxiv.org/pdf/2611.37751)) chooses which mixture-of-experts experts to keep at high precision by how often they are used, aiming at runs that fail to end. Remedy A instead prices recurrent-state widths by a measured change in the stopping rate. Other work ([Lotfi et al.](https://huggingface.co/papers/2606.00206.md), [2606.02011](https://arxiv.org/html/2606.02011), [Lost in Rounding](https://arxiv.org/pdf/2611.12127), [Liu et al.](https://arxiv.org/html/2504.04823v2)) diagnoses non-termination and does not allocate widths.

```remedies
remedies:
- name: "Exit-hazard band multipliers on own-error head prices (gated on E-0176)"
  cause: "C1: score is lost through failure to stop (HX1017 cap cut = 105%/99% of its gain over DB7; hazard ratio 1.50 codec-invariant, DB7+quad cap predicted 29.6% vs 28.71% observed; DeepScaleR 1.40), which Eq. 8's mean-token-loss adjoint does not price"
  objective: "minimise sum_h m_b(h)*e_h(w_h) s.t. bytes <= 6,998,368 incl. metadata; e_h(w) = quad readout error of head h relative to fp32, others at plan pi; m_b = [ln H(pi+_b) - ln H(pi)] / sum_{h in b}[e_h(w_h^pi) - e_h(w_h^pi+)], H = -ln(missing-exit fraction) on 512 DeepScaleR x 2 seeds, pi+_b = band b (3 GDN layers) one menu step wider"
  changed_choice: "1) measure e_h(w) for all heads and widths at pi=HX1017 under quad; 2) run 9 free-generation cells (pi and 8 widened bands); 3) compute m_b; 4) solve the knapsack per head; 5) freeze plan and price ordering; 6) score only if E-0176 shows fp32 state lowers caps"
  incumbent_choice: "Eq. 8 DP picks DB7 (cost 1.868 vs HX1017 5.385); the bar plan is HX1017 + quad"
  example: "existing: Eq. 8 ranks DB7 below HX1017 at 0.35x -> DB7; this: hazard-weighted price ranks HX1017 <= 0.9x DB7 and moves bytes into layers 10-17 when m_(4-6)/m_(1-2) exceeds Eq. 8's per-byte ratio"
  predicted: "+3.6 +- 1.7 MATH / +3.3 +- 1.3 Zebra pp over HX1017+quad on reserved 441/546 x 2 seeds (hazard x1.15: caps 12.3% vs 16.13%, 8.9% vs 12.27%)"
  rival_predicts: "if C1 is wrong: 0 +- 1.7 / 0 +- 1.3 (plan near HX1017); Eq. 8 DP + quad (DB7+quad) 68.4 / 70.7 measured on the dev set"
  falsifier: "E-0176 fp32 state does not lower caps (withdraw unscored); held-out 256-prompt DeepScaleR exit hazard not above HX1017 by 1 SE; fewer than 4 of 8 bands resolved at 2 SE; paired MATH lower 95% bound <= 0 or a resolved Zebra loss"
  control: "same DP with m_b = 1 (own error only), predicted 68 +- 3 / 71 +- 3 if the cause holds and equal to the remedy if not"
  nearest_method: "RTAQ (arXiv 2611.37751): keeps frequently used MoE experts at high precision against non-termination; this prices recurrent-state head widths by a measured per-band change in exit hazard"
  cost: "reuse select169 harness and E-0167 DP; about 2 GPU-h e-replay + 15 GPU-h hazard cells + 18 GPU-h scoring = about 35 GPU-h; run time: same bytes and quad codec, 2,456 tok/s"
- name: "Plan-conditioned replay band multipliers (fixed point)"
  cause: "C2: Eq. 8 prices heads with all other heads clean; error from layers 10-17 is amplified by narrow drifting layers 16-22; whole-plan replay ranks HX1017-type above DB7 (1.14) where Eq. 8 gives 0.35"
  objective: "same knapsack with m_b = [D(pi+_b) - D(pi)] / sum_{h in b}[e_h(w_h^pi) - e_h(w_h^pi+)], D = E-0155 whole-plan replay distance (K3 on, 24 long traces, quad), recomputed at each new plan"
  changed_choice: "1) pi0 = HX1017; 2) 9 replay cells; 3) m_b, knapsack -> pi1; 4) repeat once; 5) freeze; 6) score"
  incumbent_choice: "Eq. 8 DP -> DB7; bar HX1017 + quad"
  example: "existing -> DB7 (Eq. 8 0.35x HX1017); this -> price(HX1017)/price(DB7) <= 0.9, widening layers 10-17 heads"
  predicted: "+1.5 +- 1.7 MATH / +1.0 +- 1.3 Zebra pp over HX1017+quad (replay Spearman only 0.715, E-0155)"
  rival_predicts: "if C2 is wrong: band-widening changes D in the same order Eq. 8 gives, so the plan goes back toward DB7: about -9 / -15 pp (DB7+quad gap)"
  falsifier: "downstream-clean (layers 18-23 fp32) DB7/HX1017-type replay ratio stays >= 1.1; frozen plan's held-out replay distance not below HX1017's; paired MATH lower bound <= 0"
  control: "same DP with m_b = 1"
  nearest_method: "GGA Eq. 8 (arXiv 2610.39931): DP over per-head adjoint-weighted residuals in isolation; this measures per-band marginal replay damage with the rest of the plan quantized and re-solves to a fixed point"
  cost: "E-0155 replay harness + E-0167 DP; about 10 GPU-h replay + 12 GPU-h scoring; run time same as incumbent"
```

Needs the user: remedy A prices widths by how often generations stop, which is the use of non-termination as a price that goal_card (G-106) holds back until causation is shown. Lifting that line means using E-0176's restore result as the go-ahead. The cheapest check that it is worth it is E-0176's cap share with fp32 state against DB7 state, both under K3.
