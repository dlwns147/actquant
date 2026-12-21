# E-0184 Exp 2 confirmation: J = {11, 12, 14} CONFIRMED on behaviour (prereg_conf.md, sha e6f9527c...)
Runs: conf_00/01 (Slurm RTXPro6000, br184b, MF 200, 945 / 962 s). 40 histories at p1 (24 Qcap, 16 FH), K = 2 free full-cap rows per arm, all arms
of a history in one job with common seeds. nostop % (mean over histories) and paired effects, bootstrap over histories 95 % CI (results/exp2/conf_effects.json):
 Q (rescue, n = 24): R0 72.9 | RJ 35.4 (-37.5 [-54.2, -20.8]) | RM5 (10-14) 31.2 (-41.7 [-58.3, -25.0]) | Rall 22.9 (-50.0 [-68.8, -31.2]) | RC (19,20,22) 72.9 (+0.0 [-12.5, +12.5])
 F (harm,   n = 16): H0 12.5 | HJ 46.9 (+34.4 [+15.6, +53.1]) | HM5 59.4 (+46.9 [+28.1, +65.6]) | Hall 68.8 (+56.2 [+34.4, +78.1]) | HC 21.9 (+9.4 [0.0, +18.8])
Rule: rescue(J) -37.5 >= 19.44 pp, CI excludes 0; harm(J) +34.4 >= 7.7 pp, CI excludes 0 -> CONFIRMED. Job validity: all-layer controls pass (-50.0 / +56.2,
matching Exp 1 p1 R5 -62.5 / H5 +38 in direction; check c2: -54 was the p0 value).
Ratios of intervention effects: J's rescue is 75 % of the all-layer rescue (37.5 / 50.0) and its harm 61 % (34.4 / 56.2); 10-14: 83 % / 83 %.
These are ratios, not additive causal contributions (check c2). Per task: J rescue MATH -33.3 / Zebra -41.7, harm +37.5 / +31.3.
Localisation and confirmation reused the same selected histories; the fresh-prompt test is finding_nb.md (DB7) and D1-nb (HX1017 + quad).
The layer-count-matched control C (three of the most 2-bit-starved layers; 80 vs J's 60 2-bit heads, so NOT bit-matched) rescues nothing (0.0); its
harm +9.4 (CI touches 0) is entirely on MATH (+18.75). J beats C on both outcomes: layer-specific sensitivity, against a simple 2-bit head-count
explanation; it does not show that bit allocation is irrelevant (check c2).
Predictions: RJ 25-35 pp (observed 37.5, slightly above); HJ 10-25 (observed 34.4, above); RC, HC < 7.7 (RC held; HC 9.4, point above, CI includes 0); RM5 >= RJ (held).
Scope: benchmark histories (MATH / ZebraLogic), p1 only; diagnosis. To be confirmed on non-benchmark prompts before it enters a cost.
Accuracy of these rows not scored (nostop only).
