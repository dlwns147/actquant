# E-0184 D1: deployed path (HX1017 + quad), same-history design at p1 -- decision: DONOR (W+ rescues, Weq does not)
Prereg results/d1/prereg_d1.md (sha 0ac36a27..., amended wording on the batch-independence check before any D1 output). Gates: LS vs plain quad
engine bitwise 16/16; batch independence at MF 240 bitwise 16/16; stored E-0183 rows reproduce 18-191 tokens (sampled near-boundary draws, not byte-identical).
Jobs d1HX / d1Wp / d1Wc / d1Weq (Slurm RTXPro6000, br184q, MF 240, identical spec 7b0e8b68, plan verified in each info.json; ~1,030 s each).
24 capped (12 MATH, 12 Zebra) + 16 finished HX1017 histories, K = 2, full cap. Results results/d1/d1_effects.json:
 Capped (QC) nostop: R0 66.7 | Rall 27.1 | RJ 35.4 | W+ 33.3 | Wc 68.8 | Weq 66.7
  rescue Rall +39.6 [+22.9, +56.2]  -> STOP-EXIT not triggered (state error still limits exit under HX1017 + quad)
  rescue RJ   +31.2 [+14.6, +47.9]  = 79 % of Rall -> DB7 group replicated on the deployed path
  rescue W+   +33.3 [+18.8, +47.9]  = 84 % of Rall (one menu step up on layers 10-14, +375,808 B = +5.4 %)
  rescue Wc   -2.1 [-16.7, +10.4]   (same bytes in layers 17-23: null)
  rescue Weq   0.0 [-12.5, +12.5]   (W+ funded from layers 0-6 6/8-bit heads at 6,997,856 B: the gain disappears)
 Finished (QN) nostop: R0 3.1 %, every arm 0-6.2 %: no harm anywhere (all CIs include 0).
 Reported, not decided: W+ + stopq adds nothing (W+ +Rall 29.2, W+ +RJ 35.4); Weq + RJ 20.8 and Weq + Rall 27.1 are BELOW RJ / Rall on HX1017
 (31.2 / 39.6), consistent with donor damage that stopping the 10-14 / all-layer writes after p1 does not undo (it sits in the past state / KV).
Decision (frozen rule): W+ >= R/3 with CI excluding 0, Wc null, Weq NOT net positive -> DONOR: measure donor-head harm next.
Caveat: a width arm reads the HX1017 history to p1 with its own widths (past and future both change); stopq changes only the future.
Reading: on the deployed path the no-stop effect is located in GDN layers 10-14 AND it is width-addressable there (a finite +5.4 % on those layers
reproduces 84 % of the exact-state rescue; the same bytes in 17-23 do nothing). Taking those bytes from the 6/8-bit heads of layers 0-6 cancels it,
so layers 0-6 high-width heads are not free donors: the next measurement is which donors cost what.
