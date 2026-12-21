# E-0184 D1 follow-up (rule DONOR): which Weq donor heads carry the loss of the W+ rescue, and is the damage in the past state/KV or in future writes
(frozen before the run; coordinator 1221, budget 24 GPU-h)
Same engine, gates and panel as D1 (br184q, quad, paneld1: 24 capped + 16 finished HX1017 histories, p1, K = 2, full cap, MF 240).
Identical spec in six one-plan jobs (dn<plan>_00, sha 834a621e...): arms R0 (plan as is), S06 = stopq@0-6 at p1 (layers 0-6 exact from p1 on), Rall.
Plans (results/d1/plansdon184.json): Wp (W+), Weq (W+ + all 75 donor moves), Weq03 (W+ + the 41 donors in layers 0-3), Weq46 (34 donors in 4-6),
 Weq8 (16 donors that are 8-bit in HX1017), Weq6x (59 donors: 47 6-bit + 12 3->2 exactness moves). Subsets are not byte-neutral (Wp minus the subset's bytes).
Measures on capped histories (QC, n = 24; nostop, per-history mean over K, paired, bootstrap over histories 10,000 seed 0, 95 % CI):
 Loss(X) = nostop(X, R0) - nostop(Wp, R0)                  (W+ rescue lost by donor set X; D1 gave Wp 33.3 vs Weq 66.7 -> Loss(Weq) ~ +33)
 Past(X) = nostop(X, S06) - nostop(Wp, S06)                 (both have exact layers 0-6 after p1 and identical future elsewhere: only the
                                                             history up to p1 (state, KV, conv computed under the donor widths) differs)
 Future share = Loss(X) - Past(X).
Rules: (V) Loss(Weq) >= 10 pp with CI excl 0 (else the D1 Weq loss did not replicate: report, stop). (G) a donor subset carries the loss iff
 Loss(subset) >= 1/3 Loss(Weq) with CI excl 0; the layer split and the width split are read separately. (P) damage is in the PAST iff
 Past(Weq) >= 1/2 Loss(Weq) with CI excl 0; in the FUTURE iff Past(Weq) CI includes 0 and Loss(Weq) - Past(Weq) >= 1/2 Loss(Weq); else mixed.
 Finished histories (QN): harm reported (D1: none).
Predictions (mine): V holds; the 8-bit donors (largest per-head byte loss, 4 steps each 8->3 possible) carry >= 1/3; layers 0-3 more than 4-6
 (more 6/8-bit heads); damage mostly PAST (D1: Weq+RJ / Weq+Rall rescued less than RJ / Rall on HX1017), probability 60 %.
