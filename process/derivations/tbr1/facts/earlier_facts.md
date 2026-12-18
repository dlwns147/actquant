# Facts (with files)
- Criterion (G-80 / G-81): a benchmark-free state cost that orders equal-byte plans better than the best published modelling, then new winning plans; KV the same, second. Both unmet. Incumbent: DP over GGA 2K Eq. 8, 0.638 Spearman on 210 locked 7 MB pairs (21 plans; smallest gain detected 80 % of the time +0.27; 0.91 was set as the confirm line; e153_p4.md).
- fpt1 (first-passage / competing risks): correct, `known`; no per-head cost without a validated reduced transition kernel and a transfer bound (fpt1_review_1.md). lup1: coherent rounding loss is already inside C_w. Every local accumulated readout score: 0.48-0.68.
- Both Eq. 8 and C_w prefer H7 to HG7 and HX1017; accuracy says the reverse by 15.6 and 17.9 points (e154_p2.md). 9 of the 12 large misorders are shared.
- E-0128 p73 (e128_p73.md): with K3 KV on, single-head state costs in layers 0-11 shrink to 0.15-0.30 of their KV-off value at 2-3 bit, layers 12-23 stay (0.9-1.5); 16 heads, 32 windows. Stride 16 alone changes all bands alike. Eq. 8 is computed with full-precision KV; C_w used K3 live deltas with gradients taken at full-precision KV.
- E-0128 p76 step 3 (e128_p76.md): replay of whole plans on 24 long non-benchmark reasoning traces (benchmark overlap removed; K3 on; tokens forced from the reference): whole-plan output distance H7 7.42 > DB7 6.24 > HG7 5.50 e-3 = the accuracy order; H7 vs DB7 z 8.7, worse on 24 / 24 traces, and only after 2K tokens. Three plans only. About 0.05 GPU-h per plan.
- On short generic windows the same score misorders DB7 / H7 (E-0128 p74, 2 of 3 right).
- Against it: DW82 vs DG82 near 9 MB, the plan with the smaller whole-plan distance is 5.1 +- 2.2 points less accurate; that plan was built by minimizing the same score's per-unit costs. After this and G-87 ("the score need not be JSD") mean teacher-forced JSD was retired as the allocation score (DEC-1218-ci); it is not excluded by the user.
- E-0153 p1 (e153_p1.md) named as the missing contrast: whole-plan replay in one harness on the 7 MB plans built by Eq. 8 and the hybrids. It was never run. No whole-trace NLL or JSD exists for the 21 plans on one set of traces.
- E-0073: whole-trace NLL change ranks codecs' cap rates .77 / .89 / .93.
- Whole-plan distance is strongly sub-additive in unit costs: ratio measured / sum 0.14-0.68 by length and plan (E-0128 p24b).
- E-0128 p76: single-head costs on these traces are resolved (trace SE 4-8 %) at about 75 s per head and width; the user rejected the full head x width grid (about 65 GPU-h) as unrealistic.
- Eight GPUs on gs15 and the Slurm lanes are idle.
- Ruled out by the user: stride 1, 2-bit-base costs, head groups in state costs / plans, cost defined by benchmarks, eviction.
- Process rule: a fitted relation is a fact and a rival, not the component's model.
Math target: an equation from widths to a benchmark-free state cost that orders equal-byte plans better than Eq. 8. Open step: what the local costs leave out.
