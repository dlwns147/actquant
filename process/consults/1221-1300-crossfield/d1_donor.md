# E-0184 donor follow-up (prereg_donor.md sha 8d2feb67): the Weq loss is FUTURE damage, carried by layers 4-6 donors and by both width classes
Jobs dnWp / dnWeq / dnWeq03 / dnWeq46 / dnWeq8 / dnWeq6x (Slurm, br184q, quad, MF 240, identical spec 834a621e, plan verified in each info.json).
Panel paneld1 (24 capped QC + 16 finished QN HX1017 histories), p1, K = 2, arms R0 / S06 (= stopq@0-6 at p1) / Rall. results/d1/donor_effects.json.
 QC nostop %: Wp 33.3 / S06 31.2 | Weq 66.7 / 31.2 | Weq03 39.6 / 33.3 | Weq46 54.2 / 39.6 | Weq8 47.9 / 33.3 | Weq6x 60.4 / 33.3   (R0 / S06)
 (V) Loss(Weq) = +33.3 [+18.8, +50.0] -> replicated (same R0 rows as D1, bitwise-consistent: Wp 33.3, Weq 66.7).
 (P) Past(Weq) = 0.0 [-10.4, +10.4]; Future(Weq) = +33.3 [+14.6, +52.1] -> FUTURE damage: once layers 0-6 stop being quantised at p1, the donor
     history up to p1 (state, KV, conv written under the donor widths for prompt + 1,024 tokens) costs nothing measurable. My 'past' prediction (60 %) was wrong;
     the D1 reading 'damage sits in past state/KV' (already withdrawn after c3) is now contradicted.
 (G) layer split: Weq46 (34 donors in layers 4-6) +20.8 [+8.3, +33.3] >= 1/3 x 33.3 -> carries; Weq03 (41 donors in 0-3) +6.2 [-4.2, +18.8] -> not shown.
     width split: Weq8 (16 eight-bit donors) +14.6 [+4.2, +27.1] -> carries; Weq6x (47 six-bit + 12 three-bit->2 moves) +27.1 [+16.7, +39.6] -> carries.
     Subset losses are not additive (6.2 + 20.8 = 27 and 14.6 + 27.1 = 41.7 vs 33.3) and subsets are not byte-neutral.
 Finished (QN): every plan/arm 0-3.1 % nostop: no harm detected (small n, not excluded).
Reading: the exit-relevant budget is not 'width in 10-14' alone: taking bytes from layers 4-6 (and from 6-bit and 8-bit heads alike) re-creates the
no-stop failure through the ongoing writes of those layers. Cheap-donor search must therefore price the FUTURE write error of each donor layer;
layers 0-3 are the candidate donor pool (loss not shown, CI to +18.8), to be tested with a byte-neutral W+ funded from 0-3 only.

## Correction (dither-decode bug; re-run dn*f_00, identical spec, fixed br184q; R0 rows reproduce 80/80 bitwise for Wp and Weq)
Loss(X) is unchanged (R0 rows). S06 arms corrected (results/d1/donor_effects_fixed.json): QC nostop S06: Wp 41.7 | Weq 33.3 | Weq03 43.8 | Weq46 27.1 | Weq8 33.3 | Weq6x 43.8.
 Past(Weq) = -8.3 [-22.9, +4.2]; Future(Weq) = +41.7 [+20.8, +64.6] -> FUTURE (unchanged decision).
 Past(Weq03) +2.1 [-6.2, 10.4] | Past(Weq46) -14.6 [-27.1, -2.1] | Past(Weq8) -8.3 [-22.9, 6.2] | Past(Weq6x) +2.1 [-14.6, 18.8].
 No donor subset shows positive past damage; Weq46's past term is negative (its history under donor widths stops MORE often once 0-6 run exact).
