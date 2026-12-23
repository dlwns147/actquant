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

### Step 2b (frozen before any output; prior k1, partner E-0191 p14): which part of the weak update, at low bit? Forced text of E-0191 step 18, W5S widths, constants of W5S_ou one part at a time
ub = whole decay change, uc = entering write, ud = scalar decay (g-1)M only, ue = erasure along the key only. Endpoint and rule of E-0191 step 19: recovery of (last 64 - own control windows) >= 1.3 of 2.59 with CI above 0 = PASS; upper CI < 1.3 = NOT. Ordinary windows reported beside.
 ud PASS -> the published cause (lost scalar decay, 2612.29580) holds at low bit, and 'decay carried in the scale' is the repair to test. ue PASS, ud NOT -> updates along the key are what is lost; a scale cannot repair it. Only ub -> both together. Forecast: ub 2.0, ud 1.3, ue 0.5, uc 0.5.

### Step 2c (frozen 2026-12-23 23:53, before any output; partner p14): W5S_ou from the prefixes of E-0191 step 20
Closed within 1,024 tokens from the same texts, same seeds: W5S 26.5, exact 50.5, HX1017 63.3. CONNECTS if ou - W5S >= +12 with CI above 0 (the write correction itself restores leaving from a given text); upper CI < 12: the free-run gain would come from the earlier text.

### Step 4 (frozen 2026-12-24, before any output; consult 1224-0025): repair or over-updating? HX1017 widths, fixed
Why: the probe took HX1017 above exact (closed 53.5 against 43.8), with 2-bit heads over-updating (b +0.08).
 LHU = the EXACT model with the residual law (a, b, c per head) measured for HX1017_ou, no rounding noise (lin191.py, harness of E-0191 step 11). Free, 200 x 2, cap 16,384. Same harness on record: LH (deployed law of HX1017) 44.5 closed, 18.4 right.
 HC = HX1017 with second-pass constants HX1017_u2 (b, c about 0 at 2 bit too, a as deployed). Used only if its law run shows |mean b|, |mean c| <= 0.03 at every width with 20 or more heads.
 OVER-UPDATING if LHU - exact >= +5 closed with CI above 0 AND HC - HU <= -3.
 REPAIR, NOT OVER-UPDATING if upper CI of (LHU - exact) < +5 AND HC >= 50.
 Otherwise MIXED: report both numbers, no single cause. right reported beside.
 Forecast: LHU 49, HC 50 (mixed, leaning to over-updating).
 Also: law of W5S_uc (is b left as deployed when only the entering write is enlarged?). ATTRIBUTION to the entering write if mean b per width moves by less than 0.05 absolute; otherwise uc also changed the decay.
 About 4 GPU-h.

#### Amendment to step 4 (before any run of it)
Found by reading the residual law per head (chk4b.py): the overshoot is not a uniform 7-8 %. The median 2-bit head is at +0.02 to +0.04, but 15 (W5S_ou) and 24 (HX1017_ou) 2-bit heads, mostly layers 16-23, have b > +0.3, up to +1.3: they decay and erase up to about twice as fast as exact. It is in BOTH free arms already read, so the verdict 'CAUSE OF W5S's FAILURE CONFIRMED' is confounded by over-updating heads. Added:
 WC = W5S with second-pass constants W5S_u2 (ah = 0), free 200 x 2, same gate on its law, and at most 3 heads with b > 0.3 among the 2-bit heads.
 The W5S cause STANDS if WC - W5S >= +6.5 closed with CI above 0 and right not lower; FALLS if upper CI < 6.5; else open. The plan-difference rule of step 2 is computed again with WC and HC and replaces the old verdict.
 LHU uses the measured b, c up to 2 (the clip at 0.5 would have cut exactly these heads).
 Forecast: WC 44, HC 49, LHU 50.

#### Step 4b (frozen before any output; partner p3): does the entering write alone restore LEAVING?
W5S_c2 = the clean constants W5S_u2 with the decay part set to 0. Law run (gate: mean c within 0.03 at every width with 20 or more heads, at most 3 two-bit heads with c > 0.3, mean b per width within 0.05 of deployed). Then free from the prefixes of step 2c, same seeds: closed within 1,024 tokens. CONNECTS if c2 - W5S >= +12 with CI above 0; upper CI < 12: the likelihood gain of step 2b does not carry over to stopping. Forecast: +20.

### Step 5 (frozen 2026-12-24, before any output; consult 1224-0110): is DB7's failure the lost OLD content? Widths fixed, exact model + one part of the measured law, no noise
 LDa = only a of DB7's deployed law (all heads; about -0.04 in the 485 two-bit heads, under 0.003 elsewhere). LDb = only b, c. LHa = only a of HX1017's law. Free, 200 x 2, cap 16,384, harness lin191.py. On record: LD (a, b, c) 35.0 / 12.2, LH 44.5 / 18.4, exact 43.8 / 20.0.
 OLD CONTENT IS DB7's CAUSE (sufficient, in the law) if LDa - exact <= -5 closed with CI below 0. NOT if the lower CI of LDa - exact is above -5. LDb - exact reported: expected about 0 (DU found no gain); if LDb is also <= -5, the parts add or replace each other and neither is 'the' cause.
 LHa: DIFFERENT HEADS MATTER if LHa - LDa >= +5 with CI above 0 (nearly the same loss per head, other heads). LHa - exact > 0 with CI: forgetting itself makes HX1017 finish more.
 Limit: sufficiency in a noise-free model, not a rescue of the real codec. Forecast: LDa 36, LDb 43, LHa 46. About 4 GPU-h.
