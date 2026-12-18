# Facts (with files)
- Criterion (G-80 / G-81): a benchmark-free state cost that orders equal-byte plans better than the best published modelling, then new winning plans; KV the same, second. Both unmet. Incumbent: DP over GGA 2K Eq. 8, 0.638 Spearman on 210 locked 7 MB pairs of 21 plans (e153_p4.md); smallest gain detected 80 % of the time +0.27; 0.91 confirms, <= 0.64 refutes.
- Closed since review 3: lup1 (coherent lost updates: equal to live readout error C_w), fpt1 (first passage / competing risks: known, no per-head term without a validated transition kernel), ops1 (state price with K3 error present: exact identities, known, no plan-level forecast; ops1_review_1.md).
- Before: irl1, rwe1, stc1, srp1, tvs1, vsp1, drr1, lht1, csx1, layer epidemic, K1 stop risk. Local accumulated readout scores all lie at 0.48-0.68; C_w 0.681, difference from Eq. 8 +0.043 [-0.070, +0.126].
- Eq. 8 at the K3 operating point exists (e144_p1.md): recipes differ from clean Eq. 8 on 3.3-4.2 % of heads, less than a swap of calibration text (7.9 %); BF16 weights, 2K WikiText. Its score on the 21 plans is being computed from stored tables (CPU); not known yet.
- Finite differences behave otherwise: with K3 on, single-head state cost in layers 0-11 shrinks to 0.15-0.30 at 2-3 bit, layers 12-23 stay 0.9-1.5 (e128_p73.md; 16 heads, 32 windows, band SE about 50 %).
- Whole-plan replay on 24 long non-benchmark traces, K3 on: H7 7.42 > DB7 6.24 > HG7 5.50 e-3 = the accuracy order, where Eq. 8 and C_w misorder H7 / HG7 (e128_p76.md). Three plans. The 21-plan run (E-0155 p1) has no result yet; smoke passed.
- Against replay scores: near 9 MB the plan with the smaller distance is 5.1 +- 2.2 points less accurate; on short generic windows 2 of 3 orders are right; mean teacher-forced JSD was retired as the allocation score (DEC-1218-ci).
- Regression of head effects from random 64-head bundles was done once (e128_p66.md): short 2K generic windows, stride 128, all-2-bit base: additive held within bundles (held-out slope 1.00-1.07), CV R2 0.50-0.56, most single effects within 2 SE; its head DP was not adopted. The all-2-bit base is ruled out by the user.
- Whole-plan distance is sub-additive in unit costs: measured / sum 0.14-0.68 (E-0128 p24b).
- The 7 MB accuracy gap is a gap in finishing by the cap (312 of 319 pairs >= 80 %); whole-trace NLL change ranks codecs' cap rates .77 / .89 / .93 (E-0073; codecs, not plans).
- KV: no first test since E-0137.
- gs15's eight GPUs are mostly free and Slurm lanes are idle.
- Ruled out by the user: stride 1; 2-bit-base costs; head groups in state costs / plans; benchmark-defined cost; eviction; full head x width grids on long traces. JSD is not required and not forbidden (G-87). The PI decided (not the user) that gradient costs are not presented as ours.
- Process rule: a fitted relation is a fact and a rival, not the component's model. State before KV (G-81).
Math target: an equation from widths to a benchmark-free state cost that orders equal-byte plans better than Eq. 8. Open step: what local costs leave out.
