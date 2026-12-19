I excluded nothing, and I chose A1 and B2 for the trial.

- **Exclusions:** None of the four remedies meets an exclusion rule.
  - Every forecast beats nearest HX1017 (66.24 / 78.21) on MATH. B2 forecasts below it on ZebraLogic (76.5), but its MATH forecast is above, so `below_incumbent` does not apply.
  - The only measured ceilings are hindsight gains of 3.39 pp MATH and 11.08 pp ZebraLogic (evidence §3). Both are above the margin, so there is no `under_ceiling`.
  - No recorded failed attempt tested these changes, so there is no `repeat`.
  - Each arm costs about 7 GPU-h, so the trial fits the 64 GPU-h cap.
- **Same change:** A1 and B2 do not make the same change. A1 changes the encode to stochastic rounding and decodes plainly. B2 keeps the quad encode and changes only the decode. A2 contains A1's rule, but it adds a per-head switch, so it is a different remedy.
- **Choice:** I picked A1 and B2 because together they separate the two causes.
  - A1 removes both C1 (dither noise on unchanged content) and C2 (the edge bias).
  - B2 removes C2 alone.
  - If A1 beats B2, C1 matters beyond C2.
  - A2 is A1 plus a per-head switch, and B1 has the most confounds, because it also shortens the pure-write queue from eight to six. B1 also costs 20 GPU-h.

```selection
excluded: []
same: []
left_out: [{id: A2, arithmetic: "slots full (2 authors, 2 arms). A third arm would cost about 7 GPU-h more (total about 37 of 64), but A2 contains A1's rule and adds a per-head switch, so it separates less than B2 does"}, {id: B1, arithmetic: "slots full (2 arms). It costs about 20 GPU-h against about 7 for A1 and 14 for B2, and it also changes pure-write retention from 8 to 6, which confounds the C1 test"}]
chosen: [A1, B2]
why: "A1 (stochastic rounding, which removes both C1 and C2) and B2 (direct decode, which removes C2 only) separate the two causes at the lowest cost; A2 and B1 are left out because the two slots are full."
trial:
  question: "At fixed HX1017 widths, does SR-q (A1) or the phase-independent decode (B2) beat nearest HX1017 on generated accuracy? Does quad's ZebraLogic finished-answer loss come from the edge bias (C2) or from re-encode noise (C1)?"
  metric: "Free-generation accuracy on MATH and ZebraLogic, 16,384-token cap, two seeds, capped answers scored zero, at equal measured state bytes (HX1017 ledger 6,997,856 B)."
  margin: "+2.5 pp MATH with a positive paired 95% lower bound and no resolved ZebraLogic loss; this is the prior E-0170 lock, as the S2 margin is unknown (evidence block, margin field). No ZebraLogic-specific margin is on record, so I apply the same +2.5 pp."
  incumbent: "Nearest HX1017 at 66.24 MATH / 78.21 ZebraLogic (E-0169 p5, process/readings/E-0169-p5/reading.md). Quad on DB7 widths scored 68.44 / 70.70 (E-0170 fin)."
  arms: "Four arms, all at HX1017 widths, with the same K3 KIVI g128, PW-S8, 128-token chunk path, AWQ W4 weights and per-head widths. (1) Nearest HX1017 (incumbent). (2) Quad subtractive dither (shared control). (3) A1 SR-q: stochastic rounding on the 2-bit grid with the quad hash, plain nearest decode, one int32 encode count per row. (4) B2: quad encode and phase unchanged, decode as rf*c*z with no clamp(z-2d). The only differences are the 2-bit encode and decode rules."
  controls: "Quad on HX1017 is the shared control for both remedies: it is B2's reference (same encode, different decode) and A1's reference (same hash, subtractive rule). Nearest HX1017 is the incumbent. B2's own simplest control (the iid encoder with the direct decode) is not run; quad serves as its control."
  units: "The 930 MATH and 546 ZebraLogic development items with seed labels 162001/162002, which E-0169 and E-0170 already scored. The nearest-HX1017 cells already exist and are reused if the decode path is bit-identical; otherwise they are re-run."
  reserved: "The E-0172 audit set (441 MATH and 546 ZebraLogic items, zero recorded E-0169 overlap) is not touched. A winner is confirmed there in a later cycle."
  precision: "Observed paired SE for quad vs nearest DB7 was 1.15 pp MATH (930 items x 2 seeds, clustered by item) and 1.61 pp ZebraLogic (546 x 2). With about 1.2 and 1.6 pp, a 95% lower bound above 0 needs a gap of about 2.4 pp on MATH and about 3.2 pp on ZebraLogic. The +2.5 pp margin is reachable on MATH. On ZebraLogic only gaps of about 3.2 pp or more are resolvable. Arm-vs-arm SE is assumed similar and is measured in the trial."
  budget: "About 7 GPU-h per arm (E-0170 projection for MATH plus ZebraLogic). Three new arms (quad, A1, B2) come to about 21 GPU-h, plus 4.5 if nearest HX1017 must be re-run. The A1 replay gate (0.2 GPU-h), and B2 replay (0.2) are Stage 0. Stages: 0 replay about 0.5 GPU-h, then ZebraLogic scoring of the three arms in stages of about 4 h, then MATH. The total is about 22-26 GPU-h, under the 64 GPU-h standing cap."
  stop_if: "Stage 0 forced replay (at most 1 GPU-h). A1 is dropped if its relative state error at t=63 is above 0.3155 (nearest's value) or it diverges. B2 is dropped if forced replay diverges. If both are dropped, no scoring is run. Neither condition is met by a recorded number, since SR-q and the B2 decode have not been replayed."
  analysis: "Already follows from the record: quad's gain on MATH comes from cap rescue (cap share 46.45% to 28.71%), and 107 of its 129 ZebraLogic finished errors are cells that nearest DB7 had correct. Quad on HX1017 widths has not been measured. The unknown this trial measures is whether removing the C2 bias (B2) or both C1 and C2 (A1) restores ZebraLogic finished accuracy while keeping the cap rescue."
  prediction: "A1 70 / 80 and B2 69 / 76.5 (MATH / ZebraLogic; A1 and B2 forecast files) vs nearest HX1017 66.24 / 78.21 (E-0169 p5); quad on HX1017 is forecast at 69-70 / 72-74 (guess, not measured)."
  contribution: "A1 and B2 decide a rounding rule that leaves unchanged state content unchanged (A1) or reconstructs saturated levels exactly (B2), and they separate the two causes, vs quad's subtractive re-dither on every step, which adds U[-1,1]*s error to every element and decodes saturated elements to 2.75*s."
decision: ["A1 beats nearest HX1017 on MATH by >= 2.5 pp with a positive lower bound, and ZebraLogic is not resolved lower -> A1 becomes the candidate codec, to be confirmed on the E-0172 reserved set and then kernel-optimized", "B2 beats quad by a paired lower bound > 0 on ZebraLogic but A1 does not beat B2 -> C2 (edge bias) is the cause; keep the direct decode and drop the stochastic encode", "A1 beats both B2 and quad on ZebraLogic by a paired lower bound > 0 -> C1 (re-encode noise) matters beyond C2; test A2 (per-head mode) and B1 next", "Quad on HX1017 is at or above both remedies -> the control wins; the rounding rule is not the cause on this plan, so stop rounding changes and keep nearest HX1017", "No arm separates from nearest HX1017 or from the control within the precision of about 1.2 pp MATH and 1.6 pp ZebraLogic -> too imprecise; take the best arm to the reserved E-0172 set at larger n, or stop if the gap is under 1 pp"]
```
