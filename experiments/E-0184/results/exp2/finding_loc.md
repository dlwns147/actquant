# E-0184 Exp 2 step 0: forced-KL localisation (nominates only; prereg_loc.md sha 820f93ff...)
Runs: loc_00..06 on Slurm RTXPro6000 (br184b, MF 330; Slurm path byte-identical to gs15 on the smoke). 40 groups (24 Qcap + 16 FH histories, p1),
forced W = 512, KL to the fp32 reference row. Path check: CHKall (stopq / reencode on all 24 layers by the per-layer path) equals R5f / H5f on 40/40.
Shares (mean over histories; results/exp2/loc_shares.json): rescue s_j concentrates in the MIDDLE GDN layers 10-14 (0.168, 0.169, 0.196, 0.155, 0.202;
together 0.89), layers 7-9 and 15 add 0.06-0.09 each, layers 0-6 and 16-23 carry ~0 (|s| < 0.04). Harm shares rank alike (Spearman 0.727; 10-14 = 0.071-0.096).
Sum rescue 1.25, sum harm 0.85, sum need 0.61 (removing a single layer from stop-all restores little: layers act partly redundantly).
Not by width: layers 17-22 are the most 2-bit-starved (25-30 of 32 heads at 2 bit, 2.1-2.3 mean bits) and carry ~0; 10-14 have 19-23 2-bit heads (2.6-3.0 bits).
Prespecified groups: Glate (20-23) rescue 0.029, harm 0.032; GB2 (8,11,14,17,20-23) rescue 0.461, harm 0.239 (its share comes from 8, 11, 14).
Predictions: (a) distributed (top-4 < 0.6) FALSIFIED (top-4 0.734); (b) near-additive held (1.25); (c) Glate < 0.25 and GB2 < 0.5 held (0.46 borderline);
(d) Spearman >= 0.6 held.
Frozen rule: J = {14, 12, 11} (cumulative rescue 0.57 by descending max(s, h)). Control group (same count, lowest shares, >= as many 2-bit heads as J's 60):
C = {19, 20, 22} (80 2-bit heads, shares 0.013 each). Exploratory: M5 = 10-14.
KL is a screen: R3 in Exp 1 lowered KL while worsening nostop. J is only NOMINATED here; confirmation = conf_00/01 (prereg_conf.md).
