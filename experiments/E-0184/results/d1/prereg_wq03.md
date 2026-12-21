# E-0184 byte-neutral W+ funded only from layers 0-3 (coordinator; frozen before the run)
Plan Wq03 (code/mkw03_184.py, sha da8e11f9...; results/d1/plansw03_184.json): W+ (layers 10-14 one menu step up, +375,808 B) funded by down-moves on
layers 0-3 heads only, exactly 6,997,856 B. Layers 0-3 cannot fund it at a 3-bit floor (max 331,776 B), so the floor is 2 bit: 60 donors change
(from 3/4/6/8-bit: 6/14/26/14; to 2/3/4: 44/10/6); layers 0-3 go from 68 to 112 of 128 heads at 2 bit, all 6/8-bit heads removed. The donor follow-up
only showed that the 41 Weq donors of 0-3 (floor 3) cost +6.2 [-4.2, 18.8]; this plan is a much heavier draw on 0-3.
Runs (br184q, quad, MF 240; plan verified in info.json):
 d1Wq03_00: spec 7b0e8b68 = the D1 spec (24 capped + 16 finished HX1017 histories, p1, K = 2, arms R0 / Rall / RJ); references W+ and Weq = the existing
  d1Wp_00 / d1Weq_00 outputs of the SAME spec (reuse is bitwise-valid: engine deterministic, rows batch-independent at fixed MF, and the donor jobs
  re-ran Wp / Weq R0 rows in another spec and reproduced 33.3 / 66.7).
 d1nbWq03_00: spec ac57eb06 = the R0 rows of the 200 batch-a prompts at p0 (references d1nbHX / Wp / Weq outputs, same spec / MF).
Score and CIs as D1 / D1-nb (rescue vs HX R0, paired, bootstrap 10,000 seed 0). Primary contrasts: Wq03 vs HX R0 (net effect at equal bytes) and
 Wq03 vs W+ (cost of the 0-3 funding).
Decision: Wq03 is "net positive" iff rescue vs HX R0 > 0 with CI excluding 0 on the capped histories AND on the batch-a prompts, with no finished-history
 harm >= 7.7 pp (CI excl 0). If net positive and rescue >= 1/2 of W+'s on both: 0-3 is a usable donor pool -> per-layer-group dose next.
Predictions (mine): capped p1 rescue +15 [CI excl 0] (about half of W+, layers 0-3 donors weaker than 4-6 but this plan takes far more); batch-a
 +5 to +8 (CI may touch 0). Probability net positive on both: 45 %.
