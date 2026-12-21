# E-0184 byte-neutral W+ funded from layers 0-3 only (prereg_wq03.md sha 14d9c973): NOT net positive on both by the frozen rule (capped CI touches 0)
Plan Wq03 (6,997,856 B; layers 0-3 at 2 bit 68 -> 112 of 128 heads). Jobs d1Wq03_00 (spec 7b0e8b68) and d1nbWq03_00 (spec ac57eb06), plans verified.
W+ / Weq / HX references are the same-spec outputs of D1 / D1-nb (R0 rows only: no stopq arm is involved, so the eff_state decode bug does not touch them).
 Capped HX1017 histories, p1 (n = 24), nostop: HX 66.7 | W+ 33.3 | Weq 66.7 | Wq03 50.0
  rescue vs HX: W+ +33.3 [18.8, 47.9] | Weq 0.0 [-12.5, 12.5] | Wq03 +16.7 [0.0, 33.3]; Wq03 - W+ nostop +16.7 [-6.2, 37.5]
 Finished (n = 16): Wq03 harm +3.1 [0.0, 9.4] (not >= 7.7).
 Batch-a prompts, p0 (n = 200), nostop: HX 65.0 | W+ 53.0 | Weq 59.0 | Wq03 57.5
  rescue vs HX: W+ +12.0 [7.5, 17.0] | Weq +6.0 [1.5, 10.5] | Wq03 +7.5 [2.5, 12.5]; Wq03 - W+ +4.5 [-0.5, 9.5]
Rule: net positive iff rescue > 0 with CI excluding 0 on BOTH sets: batch-a yes (+7.5), capped no (lower bound exactly 0.0) -> not net positive.
 (the >= 1/2-of-W+ dose clause therefore not reached; point estimates are 50 % (capped) and 63 % (batch-a) of W+.)
Reading: funding W+ from layers 0-3 keeps about half of W+'s gain (Weq, funded from 0-6, kept none on the histories and half on batch-a), even though it
 pushes 44 more heads of 0-3 to 2 bit; layers 0-3 are a cheaper donor pool than 4-6, consistent with the donor follow-up (Loss(Weq03) +6.2 n.s.,
 Loss(Weq46) +20.8). Not established at the frozen confidence on the histories (n = 24, K = 2).
Predictions: capped +15 with CI excl 0 (point right, CI not); batch-a +5 to +8 (held); net positive on both 45 % (did not happen, borderline).
