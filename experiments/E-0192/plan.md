# E-0192 plan (frozen 2026-12-23 23:39, before any run)
Question: is the WEAK UPDATE of a state write the cause that separates equal-byte width plans in long reasoning, and does removing it alone bring every plan to the exact model?
Known (E-0191): one write = (1+a) old + (1+b) decay change + (1+c) entering write + noise. At W5S widths: all of a, b, c compensated -> closed 30.8 -> 42.8 (exact 43.8), right 11.2 -> 19.7 (20.0). On forced text the b, c part alone recovers 91 % of W5S's deficit before the close and halves the ordinary loss; the a part alone recovers nothing and harms. The full correction broke HX1017 (13.0 closed), with a overcorrected in 2-bit heads.
Method in one sentence: before a state is encoded, the change it is about to make is enlarged per head by the measured share that the encoder would lose, so that the stored state moves by the intended amount; old content is left as deployed.
Widths are never changed in this investigation: W5S, HX1017, DB7 as they are.
Step 1, law runs (one-write law with ah = 0): W5S_ou, HX1017_ou, DB7_u1 (DB7 gets a second pass). Gate: signed b and c sums cut by >= 60 %, brake median < 1 %.
Step 2, free runs, 200 prompts x 2 seeds, cap 16,384, as E-0190: WU, HU, then DU. Deployed: closed W5S 30.8, HX1017 47.2, DB7 33.8; exact 43.8.
 Endpoints: closed (200), right (160 maths); prompt bootstrap.
 CAUSE OF W5S's FAILURE CONFIRMED: WU - W5S >= +6.5 closed, CI above 0, right not lower.
 CAUSE OF THE PLAN DIFFERENCE: |HU - WU| <= 8.2 (half of 16.5) with the gap change (WU - W5S) - (HU - HX1017) CI above 0, AND neither arm more than 6 below exact (a collapse cannot count as a closed gap: the fault of my last rule).
 DB7: DU - DB7 >= +5 (half its distance to exact) with CI above 0 -> its text damage has the same cause; upper CI < 5 -> another cause.
 HX1017 is expected to LOSE its extra closing (47.2 -> about 44) if that was an error in its favour.
 Forecast: WU 43, HU 43, DU 42.
Step 3 if step 2 holds: why does a head lose its update (step size against the size of the change: a formula from widths and signal, no measured constants), then MATH / ZebraLogic at measured bytes against the published remedies (rounding direction 2610.15709, stochastic rounding 2611.01864, DAMP 2608.27513).
Budget 24 GPU-h: step 1 about 0.8, step 2 about 3.5.

### Amendments after partner p1 (2026-12-23 23:40, before any run)
Gate of step 1 is about attribution, not about running: per head and width, paired change of a (deployed -> with ah = 0), absolute and signed b, c, residual energy, state norm against exact over the text. ATTRIBUTION to the weak update only if the mean a per width moves by less than 20 % of its deployed size and no more heads have a > 0.001 than deployed + 5; otherwise a rescue shows the correction is useful, not which part. A failed arm does not exclude the cause.
DB7: DU passing on closing alone is not enough: then the 6,144 handover of DU's own text to HX1017 is repeated against the saved DB7 texts (does the text still lose?). right is reported beside closed in every verdict.
Free runs WU and HU start at once beside the law runs (time); they are read only after the law table.
