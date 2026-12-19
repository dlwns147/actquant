I wrote two remedies, one for each cause. No trial has run (`before.md`/`result.md` aren't here), so neither is a revision of a tested remedy. One correction to step 1 first: the "two fixed positions" I cited for C2 don't support it. E-0154 p2 found those positions aren't stop-specific and don't separate correctly ordered plan pairs from misordered ones (`E-0154/results/probes/p2.md:47-48`). C2 rests only on the cap and conclusion records.

## R1 — Growth-bounded DP (removes C1)

**Wrong decision.** Eq. 8 linearises around a fixed trajectory, so it cannot see the scale-feedback loop. It leaves head 22/16 at width 2, where the state norm grows by D = +1.655 per 1K tokens [1.39, 1.93] (E-0157).

**Rule.** A width is allowed only if the state error can at most double over the 16,384-token cap.

- **Drift D_h(b).** For each head h and width b ∈ {2,3,4,6,8}, D_h(b) is the slope of ln(‖Ŝ_h‖/‖S_h^fp32‖) per 1,000 tokens. Ŝ_h is the quantized state and S_h^fp32 the fp32 shadow state. Measure it from token 2,048 on, using E-0157's protocol: the 24 non-benchmark p76 traces, deployed PW path, fp32 shadow.
- **Allowed widths.** B_h = {b : LB95(D_h(b)) ≤ ln2/16.384 = 0.0423}.
- **Plan.** Solve min Σ_h Eq8_h(b_h) subject to Σ bytes ≤ 6,998,368 and b_h ∈ B_h. Use DB7's calibration (2K) and the same codec. If no width qualifies, use 8.

**Case: head 22/16.** D(2) = 1.655 and D(3) = 1.115 (both from E-0157) are both far above 0.0423.
- DB7 → width 2. R1 → width 4 (E-0157's screen removed the drift at 4), or 6 if D(4) still fails.
- Cost: +4,096 B of codes plus factors per head. For the 5 heads with D > 0.1 that is about 20.5 KB (0.29% of the ledger), freed by the DP from the heads with the lowest Eq. 8 cost per byte.

**Difference from E-0157's screened DP.** That screen excluded every detectable positive drift: 190 head-widths, 36 heads changed, Eq. 8 cost ×3.1. This rule bounds growth over the horizon, so I expect 5 to 27 heads to change. Its accuracy has never been scored.

**Prediction.**

| Contrast | MATH | ZebraLogic |
|---|---|---|
| R1 − DB7 | +3 ± 3 pp | +3 ± 4 pp |
| DB7 − G7 | ≈ +23.75 ± 2.69 pp (archive) | — |

The R1 numbers are a guess. The upper reference is P69HG7, which has 22/16 at width 3 plus other changes and scored +7.78 ± 1.56 over DB7. If C1 is wrong, R1 − DB7 is 0 ± 1.1 pp (projected SE).

## R2 — Stop-readout price (removes C2)

**Wrong decision.** Eq. 8 prices next-token NLL on WikiText-2, which contains no end-of-thinking events. The loss is the stop that never comes after a stated answer: 72–80% of capped-only rows (E-0153 p5).

**What changes.** The loss inside Eq. 8; the codec, DP and byte budget stay as they are.

1. **Traces.** Generate 64 thinking-mode traces with the FP32-state teacher (W4, K3) on non-verdict math word problems (GSM8K train, task-format inputs only). Cap at 16,384 tokens and keep the traces that emit `</think>`.
2. **Stop log-odds.** ℓ_t = log p_t − log(1 − p_t), where p_t is the teacher's probability of `</think>` at position t.
3. **Weights.** w_t = p_t(1 − p_t), which is dp_t/dℓ_t. There is no threshold.
4. **Loss.** L_stop = Σ_t w_t ℓ_t. Backpropagate it once to get the write-back gradients G_{h,τ}.
5. **Price.** C_h(b) = Σ_τ ⟨G_{h,τ}, R_{h,τ}(b)⟩². R_{h,τ}(b) is the codec residual of the state write at step τ, so this is Eq. 8's form with the stop loss in place of NLL.
6. **Plan.** Run the same DP at 6,998,368 B.

**Why this isn't the failed 16K-calibrated Eq. 8 (−18.75 pp).** That attempt used all-token NLL, where stop chances are under 0.1% of positions. Here the stop readout is the whole loss.

**Case: the HX1017 exchange at layer 17.** DB7 under Eq. 8 keeps H16 = 3, H27 = 2. HX1017 has H16 = 2, H27 = 3, reversed Eq. 8 in E-0165, and scored +9.17 ± 2.17 over DB7. R2 picks HX1017's assignment if:

C_{17/27}(2) − C_{17/27}(3) > C_{17/16}(2) − C_{17/16}(3)

**Gate before any accuracy run.** This case isn't measured yet. If R2 agrees with Eq. 8 here and changes fewer than 20 heads relative to DB7, it is the same method as DB7 and is dropped.

**Prediction.** R2 − DB7 is +5 ± 4 pp on MATH and +8 ± 6 pp on ZebraLogic.
- The addressable part is 0.48 × 30.6 ≈ 14.7 pp (stated-right share of excess caps × the DB7–FP32 deficit).
- Recovering about a third of that is a guess. The ZebraLogic figure is also a guess.
- I also predict R2's cap rate is at least 5 pp below DB7's 54.8%.
- If C2 is wrong, R2 − DB7 is ≤ 0. The transplanted energy prices scored −33 pp.

**Nearest published method.** [RTAQ](https://arxiv.org/abs/2611.37751) keeps the routed MoE experts that control termination at higher weight precision. R2 prices recurrent-state heads, which are runtime memory, by the gradient of the stop log-odds. Lotfi et al. ([2606.00206](https://arxiv.org/abs/2606.00206)) treat the same failure by penalising logits at decode time rather than by allocating precision.

## Cost

| Item | GPU-h | Basis |
|---|---|---|
| R1 width-drift table | ~6 | E-0157 used 2.43 at plan level; this is a guess |
| R2 traces + 16K backward passes | ~8 | guess |
| Four-arm contest (G7, DB7, R1, R2) | 25.4 | evidence §8 |
| Two controls | ~12 | about 6.2 per arm |
| **Total** | **≈ 51** | under the 64 GPU-h cap |

Run time is unchanged for both remedies: same codec and bytes, so DB7's 4,562 tok/s. That is still below the 6,000 tok/s serving requirement, and neither remedy fixes it.

```remedies
remedies:
- name: "Growth-bounded DP"
  cause: "C1: the codec sets its scales from the quantized state, so at width 2 a few heads run away geometrically (22/16 D=+1.655 per 1K, norm 4.7e8; E-0157, E-0158). Eq. 8 linearises on a fixed trajectory and cannot see this"
  objective: "B_h={b: LB95(D_h(b)) <= ln2/16.384=0.0423}, D_h(b)=slope of ln(||S_hat_h||/||S_h_fp32||) per 1K tokens from token 2,048, 24 non-benchmark p76 traces, deployed PW path; min sum_h Eq8_h(b_h) s.t. sum bytes <= 6,998,368, b_h in B_h"
  changed_choice: "1) measure D_h(b) for 768 heads x widths {2,3,4,6,8}; 2) drop the widths that fail the bound (fall back to 8 if none pass); 3) run DB7's Eq. 8 DP (2K calibration) on the allowed widths; 4) lock the plan"
  incumbent_choice: "DB7 (Eq. 8 DP): head 22/16 and four other high-drift heads at width 2"
  example: "head 22/16: D(2)=1.655, D(3)=1.115 > 0.0423 -> DB7 width 2, R1 width 4 (6 if D(4) fails); about +4,096 B per head, about 20.5 KB for 5 heads, freed from the heads with the lowest Eq. 8 cost per byte"
  predicted: "R1-DB7 MATH +3 +/- 3 pp, Zebra +3 +/- 4 pp (guess; upper reference P69HG7 +7.78 +/- 1.56, E-0153)"
  rival_predicts: "if C1 is wrong: R1-DB7 0 +/- 1.1 pp; DB7-G7 about +23.75 +/- 2.69 pp (archive)"
  falsifier: "simultaneous 95% upper bound of R1-DB7 < +2 pp on MATH and a capped-item contrast <= 0"
  control: "same DP but forcing 5 non-drifting width-2 heads (LB95 D <= 0, matched Eq. 8 marginal cost) to width 4"
  nearest_method: "PACE-4/8 promotes heads by linear retained error e/(1-a^2d); it cannot see nonlinear scale-feedback growth. E-0157 screened DP excludes every detectable drift (36 heads changed, never scored); R1 bounds growth over the 16K horizon"
  cost: "about 6 GPU-h drift table (guess), CPU DP; same codec and bytes; run time equal to DB7 (4,562 tok/s RC=0)"
- name: "Stop-readout price"
  cause: "C2: Eq. 8 prices WikiText NLL, which has no end-of-thinking events; the lost score is a missed stop after a stated answer (72-80% of capped-only rows, E-0153 p5; cap 75.8 vs 58.8%, E-0136)"
  objective: "l_t=log p_t-log(1-p_t), p_t = teacher prob of </think>; w_t=p_t(1-p_t); L_stop=sum_t w_t l_t; C_h(b)=sum_tau <G_h,tau, R_h,tau(b)>^2, G = write-back gradient of L_stop, R = codec residual of write tau; DP min sum C_h(b_h) s.t. bytes <= 6,998,368"
  changed_choice: "1) 64 FP32-state teacher thinking traces on GSM8K-train prompts, cap 16,384, ending in </think>; 2) one backward of L_stop per trace; 3) price every head-width with the Eq. 8 formula on L_stop; 4) same DP and codec; 5) gate: drop if fewer than 20 heads differ from DB7 and the L17 case agrees with Eq. 8"
  incumbent_choice: "DB7: Eq. 8 on 2K WikiText NLL keeps L17 H16=3, H27=2"
  example: "L17 exchange: Eq. 8 -> H16=3,H27=2 (DB7); HX1017 H16=2,H27=3 scored +9.17 +/- 2.17 pp; R2 picks HX1017's assignment if C_17/27(2)-C_17/27(3) > C_17/16(2)-C_17/16(3) (to be measured)"
  predicted: "R2-DB7 MATH +5 +/- 4 pp (0.48 x 30.6 = 14.7 pp addressable, a third recovered = guess), Zebra +8 +/- 6 pp (guess); cap rate at least 5 pp below DB7's 54.8%"
  rival_predicts: "if C2 is wrong: R2-DB7 <= 0 (transplanted energy prices -33 pp, E-0156); DB7-G7 about +23.75 pp"
  falsifier: "simultaneous upper bound of R2-control < +2 pp on MATH, or R2 cap rate not at least 5 pp below DB7's"
  control: "Eq. 8 with all-token NLL on the same 64 self-generated traces, same machinery"
  nearest_method: "RTAQ (arXiv 2611.37751) keeps termination-controlling MoE experts at higher weight bits; R2 prices recurrent-state heads (runtime memory) by stop log-odds gradients"
  cost: "about 8 GPU-h traces plus 16K backward passes (guess); GGA gradient code with the loss swapped; same codec and bytes; run time equal to DB7"
```

Sources:
- [RTAQ: Reasoning Termination Aware Quantization for MoE](https://arxiv.org/abs/2611.37751)
- [Quantized Reasoning Models Think They Need to Think Longer, but They Do Not](https://arxiv.org/abs/2606.00206)
- [arXiv 2606.02011](https://arxiv.org/html/2606.02011)
- [Beyond 4 bits (arXiv 2610.28537)](https://arxiv.org/pdf/2610.28537)
