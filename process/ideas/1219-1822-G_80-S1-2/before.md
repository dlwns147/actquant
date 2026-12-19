# The first round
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

## B1
- name: Complete-plan interference search
- cause: Additive write costs omit downstream interaction; replay corrects 11/12 large live-score errors.
- objective: Minimize mean teacher-to-plan JS on forced prefixes under 6,998,368 B.
- changed_choice: Replay complete allocations and paired width exchanges jointly.
- incumbent_choice: Minimize additive Eq. 8 costs with GGA pivots.
- example: HX0 5.2413 versus HX1017 5.3846; replay favors HX1017 by 0.000683.
- predicted: MATH 51 ± 8%, Zebra 27 ± 11%, ordering error 15 ± 7%, E-0153/E-0155 extrapolation.
- rival_predicts: DB7 46 ± 7%, G7 23 ± 7% MATH.
- falsifier: No ordering improvement and simultaneous upper bound below +4 pp versus DB7.
- control: DB7 with the same feasible width menu.
- nearest_method: EvoPress uses output KL for compression search; this evaluates recurrent codec interactions.
- cost: Two engineering days, 8 GPU-h estimated, zero extra runtime bytes or operations.

## B2
- name: Completion-probability matching
- cause: Missed reasoning exits contribute to excess caps; E-0153 p5 broad conclusion share 48.2%.
- objective: Minimize prompt-mean squared teacher-candidate noncompletion probability difference.
- changed_choice: Estimate paired completion risk with independent seed halves and select on fresh prompts.
- incumbent_choice: Price individual writes independently of eventual completion.
- example: HX0 versus HX1017 pooled squared risks 0.0408 versus 0.0019 at teacher cap 0.45; conditional comparison unmeasured.
- predicted: MATH 55 ± 9%, Zebra 31 ± 13%, ordering error 12 ± 8%, E-0153 extrapolation.
- rival_predicts: Whole-plan replay 51 ± 8%, G7 23 ± 7% MATH.
- falsifier: Reduced calibration risk fails to reduce held-out excess caps and accuracy ordering errors.
- control: Whole-plan forced-token replay without completion scoring.
- nearest_method: RTAQ protects designated termination experts; this matches free-running completion probabilities.
- cost: One engineering day, 12 GPU-h estimated, zero extra runtime bytes or operations.

# Trial of process/ideas/1219-1822-G_80-S1 (fixed text, written by scripts/idea.py from the selection: never edit it)

Basis: selection process/ideas/1219-1822-G_80-S1
Method: selected process/ideas/1219-1822-G_80-S1
Plan step: 1219-1822-G_80 S1
Question: At the 4.45-bit state cap, do growth screening or complete-plan replay improve held-out answer ordering and freely generated accuracy relative to their controls, DB7 and published GGA+PW?
Goal metric: Per-task pairwise plan-ordering error against freely generated answer accuracy, with simultaneous item-clustered 95% accuracy contrasts on MATH and ZebraLogic and RULER-hard retrieval accuracy alongside. Use the recorded answer scorers, count benchmark cap hits as wrong, and keep the 16,384-token generation limit. Freeze predicted orders before generation. Count a prediction tie as half an error and report verdict ties separately. Recompute verdict orders in paired item-cluster bootstrap replicates to show how many pair signs the data resolve.; useful margin +4 pp MATH a−b design target, 0.812 projected power for E-0162's original three-contrast family. The six-contrast family below projects about 0.74 power at the same useful gain. Archive Spearman ≥0.91 confirms and ≤0.64 refutes under its original rule. Prospective ordering and retrieval margins are unknown.
Contrast: Five plans, scored with G7 first, then DB7, A1, A1's sham and B1. All use Qwen3.5-4B, actquant asymmetric-clipped AWQ W4, fixed K3 g128 KV, PW-S8, the same real 128-token cache path with reference-codec execution, and the same state cap. Keep the published G7 pivots. A1 uses the 24 non-verdict p76 forced traces and FP32-state shadows to estimate per-head, per-width slopes after token 2,048 on the deployed PW recurrence. Use common head inputs for the width sweep, retain widths with trace-level LB95(D) ≤ 0.0423 per 1K tokens, use width 8 if none pass, and solve DB7's 2K Eq. 8 DP once. The sham uses the same DP and forces five width-2 heads with LB95(D) ≤ 0 to width 4, choosing the closest Eq. 8 marginal-cost matches. B1 starts at DB7 and replays complete plans on disjoint non-verdict forced prefixes against the bf16 teacher, using mean teacher-to-plan JS. For the bounded search, prelock up to three rounds of 24 distinct equal-byte paired width exchanges per round, proposed in increasing Eq. 8 cost, and move only to a replay winner. Use a fixed layer/head order for ties. Each exchange is priced by replaying the resulting complete plan. Freeze plans, byte ledgers, score rules, calibration and verdict manifests, and rival forecasts before opening any verdict rows.
Reference: DB7, clean 2K Eq. 8 per-head DP, scored 46.67% MATH versus published two-stage G7k3 at 22.92%, paired +23.75 ± 2.69 pp, E-0153 p2_pairs_oriented.csv row 201. DB7 scored 22.92% ZebraLogic on the separate E-0156 p3 panel. Faithful packed scores are pending.
Controls: A1 vs the five-head sham tests targeted growth screening against promotions of comparable Eq. 8 price. B1 vs DB7 tests selecting by complete-plan JS on the same feasible width menu and ledger against additive Eq. 8 selection. Also compare each remedy with DB7 and G7. For ordering, freeze the Eq. 8, A1 feasibility-then-Eq. 8, and B1 replay predictions on common scored pairs. Keep out-of-menu pairs, including G7 pivots where applicable, visible as coverage limits and report each score's coverage.
Units: E-0162 set A, 930 MATH items × 2 seeds and 546 ZebraLogic puzzles × 2 seeds, plus retrieval. G7, DB7 and two remedies, with the requested A1 sham as a fifth plan on the same units. Freeze the fresh subset from E-0162 results/data/sets162.json by stratified selection before scoring, and use seed IDs 162001 and 162002 for every answer-scored plan. MATH is drawn from A0-stopped strata. ZebraLogic set A includes forty grids with both dimensions 4–6. Report the A0 selection and the easy-grid mix, including the 26 puzzles in grid shapes with recorded room above DB7. Lock and freshness-check a common RULER-hard manifest before scoring it.; untouched, never read here: Unknown. No unread confirmation manifest is established by the records.
Precision: Use paired item averages over the two common seeds. E-0162 p1 gives SE = 100 × sqrt((v_between + v_within/2)/n) pp. The high proxy gives MATH 100 × sqrt((0.0360 + 0.2049/2)/930) = 1.22 pp for remedy vs remedy, with the archived remedy-vs-DB7 and remedy-vs-G7 proxies at 1.08 and 1.10 pp. The Zebra high proxy gives 100 × sqrt((0.0184 + 0.2715/2)/546) = 1.68 pp. For six prespecified contrasts per task, the planning critical value is 2.64, giving half-widths of 3.22 pp on high-proxy MATH and 4.43 pp on high-proxy Zebra. Thus the locked MATH panel can resolve a +4 pp difference with roughly Φ(4/1.22 − 2.64) = 0.74 power under that proxy. Use paired item-cluster intervals for the six contrasts A1−B1, A1−sham, each remedy−DB7 and each remedy−G7. Ordering and retrieval precision remain unprojected.
Budget: 64 GPU-h experiment cap and 6,998,368 B state ledger per arm. Correct the evidence block's Zebra estimate using E-0162 p1's recorded 0.00196 GPU-h per puzzle-seed-plan, which gives 546 × 2 × 4 × 0.00196 = 8.56 GPU-h for four arms. With the sham, MATH is 930 × 2 × 5 × 0.00133 = 12.37 GPU-h, Zebra is 546 × 2 × 5 × 0.00196 = 10.70, and retrieval is 0.96 × 5/7 = 0.69. Add A1's estimated 6, B1's estimated 8 and at most 1 GPU-h for reference-path feasibility checks, for about 38.8 GPU-h. The scoring costs are projections. Stage reference-path checks, calibration and locking, then common verdict batches in approximately four-hour wall-clock blocks, splitting either phase across blocks as needed and counting all attempts against 64 GPU-h.
Prediction: A1 at roughly 49.7% MATH and 25.9% ZebraLogic (A.md forecasts +3 ± 3 pp MATH and +3 ± 4 pp ZebraLogic added to the respective historical DB7 references) and B1 at 51 ± 8% MATH, 27 ± 11% ZebraLogic and 15 ± 7% ordering error (B.md extrapolation from E-0153/E-0155) vs DB7 at 46.67% MATH and 22.92% ZebraLogic on separate archived panels (E-0153 row 201 and E-0156 p3).
Contribution: new — A1 screens allowable widths by a bound on deployed scale-feedback growth before Eq. 8 allocation vs PACE's retained local rounding-energy rule and E-0157's detectable-positive-drift screen. B1 uses complete-plan replay to choose new equal-byte exchanges vs E-0155's replay ranking of a frozen candidate list and DB7's additive per-head allocation.; source: process/ideas/1219-1822-G_80-S1/select.md
Stop if: Use at most 1 GPU-h for reference-path feasibility checks on non-verdict inputs. Smoke each locked plan on one item. Stop before opening verdict rows if the reference path fails to reproduce the prescribed codec values through the real 128-token chunk-to-decode and PW queue transitions, including the 2-bit boundary and G7 pivots, if a plan exceeds the common ledger cap or a remedy coincides with its control, if freshness fails, or if projected cost exceeds 64 GPU-h. Score the scientific trial on the reference path as specified in process/plans/1219-1822-G_80/plan.md and CHARTER.md lines 94–95. Equal measured packed peak, packed codec-oracle equality and ≥6,000 generated tok/s per RTX PRO 6000 apply to deployment. E-0163 p2 records a packed mismatch and throughput of 4,562 tok/s for DB7 and 5,238 for G7.
Analysis: For 22/16, the recorded slope at width 2 has LB95 +1.43, above log(2)/16.384 = 0.0423, so A1 removes DB7's width-2 choice in that example. E-0157 used a zero-drift screen and iterative re-solving, changed 36 heads and never scored accuracy. B1's example changes the Eq. 8 order from HX0 over HX1017 (5.2413 < 5.3846) to HX1017 over HX0 by 0.000683. E-0155 reproduced that replay order on locked plans and did not test a new exchange-search winner. A2's stop-specific gradient and B2's prompt-conditional completion risk also remain eligible. The trial measures whether the two selected allocation changes improve fresh answer ordering and accuracy beyond their controls.
Derivation: none — the remedies' causes and equations are below and in process/ideas/1219-1822-G_80-S1
Feeds: not math — a scored trial of a method; a missed prediction goes back to its author
Grounding: process/ideas/1219-1822-G_80-S1/evidence.md
Already measured: process/ideas/1219-1822-G_80-S1/evidence.md, failed attempts
Advances: G-80 — test
Plan: the goal's final score of every arm on the same units, in this one call

Winner: a remedy advances only when its paired gain over the incumbent exceeds the useful margin and two paired standard errors and it meets every constraint; two that do and lie within two paired standard errors of each other: the cheaper; none: the incumbent stays. Report each arm's score, the paired differences with their standard errors, and 12 paired outputs.

Decision:
- A remedy gains at least +4 pp on MATH over its control and DB7 with simultaneous lower bounds above zero, lowers ordering error on resolved pairs, and shows no resolved Zebra or retrieval loss -> advance that locked remedy to confirmation after establishing an unread manifest.
- Both remedies meet that criterion -> advance one only if their direct MATH contrast resolves a useful advantage with consistent ordering and retrieval, otherwise retain both as supported and leave their relative rank open.
- The sham wins or matches A1 within a resolved useful-gain bound -> credit the promotion control and retire the claimed advantage of targeting growth. If A1's simultaneous upper bound over DB7 is below +2 pp and its capped-item contrast is nonpositive, apply A1's registered falsifier.
- DB7 wins or B1's simultaneous upper bound over DB7 is below +4 pp with no ordering improvement -> retain additive selection and retire B1's claimed advantage. If G7 leads on the matched verdict, carry G7 forward as the baseline.
- Ordering improves while accuracy fails the useful-gain test, or accuracy improves while ordering does not -> record the supported result only. A resolved retrieval loss blocks a G-80 advance.
- Intervals straddle the useful-gain decision, verdict ranks are unstable, or retrieval is too imprecise to establish the required comparison -> report too imprecise to tell for that outcome and leave the claim open.
- Reference-path qualification fails -> record the measured blocker and leave the remedies unscored.

## Remedy A1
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

## Remedy B1
- name: Complete-plan interference search
- cause: Additive write costs omit downstream interaction; replay corrects 11/12 large live-score errors.
- objective: Minimize mean teacher-to-plan JS on forced prefixes under 6,998,368 B.
- changed_choice: Replay complete allocations and paired width exchanges jointly.
- incumbent_choice: Minimize additive Eq. 8 costs with GGA pivots.
- example: HX0 5.2413 versus HX1017 5.3846; replay favors HX1017 by 0.000683.
- predicted: MATH 51 ± 8%, Zebra 27 ± 11%, ordering error 15 ± 7%, E-0153/E-0155 extrapolation.
- rival_predicts: DB7 46 ± 7%, G7 23 ± 7% MATH.
- falsifier: No ordering improvement and simultaneous upper bound below +4 pp versus DB7.
- control: DB7 with the same feasible width menu.
- nearest_method: EvoPress uses output KL for compression search; this evaluates recurrent codec interactions.
- cost: Two engineering days, 8 GPU-h estimated, zero extra runtime bytes or operations.

Operations below say where and how to run. They never change the arms, controls, units, metric or rules above; on a conflict, or when a remedy cannot be built as written, stop and report it.
<!-- end of the fixed text -->
