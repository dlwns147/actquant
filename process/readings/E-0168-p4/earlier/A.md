## A1
- name: Growth-bounded DP
- cause: C1: the codec sets its scales from the quantized state, so at width 2 a few heads run away geometrically (22/16 D=+1.655 per 1K, norm 4.7e8; E-0157, E-0158). Eq. 8 linearises on a fixed trajectory and cannot see this
- objective: B_h={b: LB95(D_h(b)) <= ln2/16.384=0.0423}, D_h(b)=slope of ln(||S_hat_h||/||S_h_fp32||) per 1K tokens from token 2,048, 24 non-benchmark p76 traces, deployed PW path; min sum_h Eq8_h(b_h) s.t. sum bytes <= 6,998,368, b_h in B_h
- changed_choice: 1) measure D_h(b) for 768 heads x widths {2,3,4,6,8}; 2) drop the widths that fail the bound (fall back to 8 if none pass); 3) run DB7's Eq. 8 DP (2K calibration) on the allowed widths; 4) lock the plan
- incumbent_choice: DB7 (Eq. 8 DP): head 22/16 and four other high-drift heads at width 2
- example: head 22/16: D(2)=1.655, D(3)=1.115 > 0.0423 -> DB7 width 2, R1 width 4 (6 if D(4) fails); about +4,096 B per head, about 20.5 KB for 5 heads, freed from the heads with the lowest Eq. 8 cost per byte
- predicted: R1-DB7 MATH +3 +/- 3 pp, Zebra +3 +/- 4 pp (guess; upper reference P69HG7 +7.78 +/- 1.56, E-0153)
- rival_predicts: if C1 is wrong: R1-DB7 0 +/- 1.1 pp; DB7-G7 about +23.75 +/- 2.69 pp (archive)
- falsifier: simultaneous 95% upper bound of R1-DB7 < +2 pp on MATH and a capped-item contrast <= 0
- control: same DP but forcing 5 non-drifting width-2 heads (LB95 D <= 0, matched Eq. 8 marginal cost) to width 4
- nearest_method: PACE-4/8 promotes heads by linear retained error e/(1-a^2d); it cannot see nonlinear scale-feedback growth. E-0157 screened DP excludes every detectable drift (36 heads changed, never scored); R1 bounds growth over the 16K horizon
- cost: about 6 GPU-h drift table (guess), CPU DP; same codec and bytes; run time equal to DB7 (4,562 tok/s RC=0)

## A2
- name: Stop-readout price
- cause: C2: Eq. 8 prices WikiText NLL, which has no end-of-thinking events; the lost score is a missed stop after a stated answer (72-80% of capped-only rows, E-0153 p5; cap 75.8 vs 58.8%, E-0136)
- objective: l_t=log p_t-log(1-p_t), p_t = teacher prob of </think>; w_t=p_t(1-p_t); L_stop=sum_t w_t l_t; C_h(b)=sum_tau <G_h,tau, R_h,tau(b)>^2, G = write-back gradient of L_stop, R = codec residual of write tau; DP min sum C_h(b_h) s.t. bytes <= 6,998,368
- changed_choice: 1) 64 FP32-state teacher thinking traces on GSM8K-train prompts, cap 16,384, ending in </think>; 2) one backward of L_stop per trace; 3) price every head-width with the Eq. 8 formula on L_stop; 4) same DP and codec; 5) gate: drop if fewer than 20 heads differ from DB7 and the L17 case agrees with Eq. 8
- incumbent_choice: DB7: Eq. 8 on 2K WikiText NLL keeps L17 H16=3, H27=2
- example: L17 exchange: Eq. 8 -> H16=3,H27=2 (DB7); HX1017 H16=2,H27=3 scored +9.17 +/- 2.17 pp; R2 picks HX1017's assignment if C_17/27(2)-C_17/27(3) > C_17/16(2)-C_17/16(3) (to be measured)
- predicted: R2-DB7 MATH +5 +/- 4 pp (0.48 x 30.6 = 14.7 pp addressable, a third recovered = guess), Zebra +8 +/- 6 pp (guess); cap rate at least 5 pp below DB7's 54.8%
- rival_predicts: if C2 is wrong: R2-DB7 <= 0 (transplanted energy prices -33 pp, E-0156); DB7-G7 about +23.75 pp
- falsifier: simultaneous upper bound of R2-control < +2 pp on MATH, or R2 cap rate not at least 5 pp below DB7's
- control: Eq. 8 with all-token NLL on the same 64 self-generated traces, same machinery
- nearest_method: RTAQ (arXiv 2611.37751) keeps termination-controlling MoE experts at higher weight bits; R2 prices recurrent-state heads (runtime memory) by stop log-odds gradients
- cost: about 8 GPU-h traces plus 16K backward passes (guess); GGA gradient code with the loss swapped; same codec and bytes; run time equal to DB7
