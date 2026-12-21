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
 Direct donor loss (Weq vs W+, paired): 33.3 pp [18.8, 50.0]; it appears on both tasks (QC nostop MATH /24: R0 20, W+ 10, Weq 21; Zebra 12, 6, 11).
 Reported, not decided: W+ + stopq adds nothing (W+ +Rall 29.2, W+ +RJ 35.4). Past vs future damage is UNRESOLVED (check c3): with W+ held fixed,
 Weq+Rall vs W++Rall differs by only 2.1 pp [-10.4, 14.6]; comparing Weq+Rall with HX+Rall also changes the recipient widths, so it cannot test past
 damage. The matched test is the donor follow-up (prereg_donor.md, S06 arms).
Decision (frozen rule): W+ >= R/3 with CI excluding 0, Wc null, Weq NOT net positive -> DONOR: measure donor-head harm next.
Caveat: a width arm reads the HX1017 history to p1 with its own widths (past and future both change); stopq changes only the future.
Reading: on the deployed path the no-stop effect is located in GDN layers 10-14 AND it is width-addressable there (a finite +5.4 % on those layers
reproduces 84 % of the exact-state rescue; the same bytes in 17-23 do nothing). Taking those bytes from the 6/8-bit heads of layers 0-6 cancels it,
so the donor package is not free: the next measurement is which donors cost what. The package includes 12 three-bit heads (3->2 exactness moves)
besides 47 six-bit and 16 eight-bit heads, so the loss is not yet attributable to high-width heads alone. Finished-history safety is inconclusive
(Rall harm +3.1 [-6.2, 12.5]: no harm detected, meaningful harm not excluded).

## Correction (2026-12-21, dither-decode bug in stopq under quad; re-run d1HXf_00, identical spec, fixed br184q)
br184b.eff_state decoded quad 2-bit codes without subtracting the dither, so every stopq arm started its exact phase from a state with a one-shot
dither-sized error on the stopped 2-bit heads. Fixed (br184q eff_state_q, d170._dec_codes at phase TT-1); R0 rows reproduce 80/80 bitwise.
Corrected (results/d1/d1_effects_fixed.json): capped nostop R0 66.7 | Rall 41.7 | RJ 39.6;  rescue Rall +25.0 [+8.3, +41.7] (was +39.6),
RJ +27.1 [+12.5, +41.7] (was +31.2). W+ / Wc / Weq unchanged (no stopq). Finished: no harm.
Decision re-read with R = 25.0: STOP-EXIT not triggered; W+ +33.3 >= R/3 (CI excl 0), Wc null, Weq not net positive -> DONOR (unchanged);
RJ >= R/3 -> replicated (unchanged). Note W+ (+33.3) now exceeds Rall (+25.0): stopping quantisation at p1 keeps the past error, W+ changes past and
future widths, so Rall is not a ceiling for width arms on these histories either. The 'W+ / RJ = 84 % / 79 % of Rall' ratios above are superseded.
