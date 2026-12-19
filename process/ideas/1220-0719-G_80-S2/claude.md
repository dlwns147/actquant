No `before.md` or `result.md` exists, so there is no trial result to revise. Both remedies below follow from the two causes found in step 1, read against `tried.md`. One finding there changes the design. In the earlier forced-replay check of dither schedules (`scouts/1220-0120-gemini/check/RESULT.md`), two phase schedules diverged: a phase held fixed in time, and the golden-ratio Weyl step. So the obvious fix for cause C1, re-using one dither phase so that re-encoding unchanged content is idempotent, is already closed. What stays open is an idempotent rounding that still draws fresh randomness every step.

**Decision the existing codec gets wrong.** Every decode step re-encodes the whole 2-bit tile. Take an element whose normalized value `y` sits exactly on its code level because only the head's decay touched it.
- Nearest keeps it exactly, but it also drops small updates. Those dropped updates are what cause the cap hits.
- Quad (subtractive dither) decodes `z − 2d_t` with a fresh phase. It adds error uniform on ±1 (variance 1/3 in `y` units) at every step, whether the element changed or not. At the clip edge it also has an inward bias of −0.25.

The rule that gets both right is unbiased stochastic rounding without a subtractive phase. It maps a value already on a level to itself, so unchanged content gets zero error. It moves a value a distance `r` above its lower level up with probability `r`, which keeps it unbiased and so removes the dropped updates. Its error variance is `r(1−r)·4` in `y` units, which grows with how far the element actually moved. It never reconstructs outside [−3, 3], so the clip-edge bias of cause C2 is gone as well ([Croci et al. 2022](https://royalsocietypublishing.org/doi/10.1098/rsos.211631)).

The cost is that for content spread evenly across a cell, the average variance is 2/3. That is twice the subtractive 1/3, so stochastic rounding loses on heads whose content moves a lot every step. Remedy 2 prices that trade per head.

**Worked case** (2-bit level 1, scale unchanged between steps):
- Untouched element, y = 1.00. Nearest stores 1, with error 0. Quad gives 1 + U[−1, 1], with variance 1/3. Stochastic rounding stores 1, with error 0.
- Small update, y = 1.10. Nearest stores 1, so the 0.10 is lost every step. Quad is unbiased but has variance 1/3. Stochastic rounding stores 3 with probability 0.05 and 1 otherwise: unbiased, variance 0.19.

**Closest published methods.**
- [BReD](https://arxiv.org/pdf/2611.33951) uses block-shared subtractive dither with seed replay on low-bit EMA optimizer states. The difference: it re-dithers every step, while these remedies make re-encoding unchanged content exact.
- Lost in Rounding applies conditionally unbiased stochastic rounding to bf16 writeback. The difference: here it runs on a 2-bit grid with refit factors and is chosen per head.

```remedies
remedies:
- name: "Idempotent unbiased stochastic rounding of the 2-bit state (SR-q)"
  cause: "C1: subtractive dither adds U[-1,1]*s error on every re-encode, even of unchanged content (E-0170 p1: one encode per decode step; quad worse than rtn in 58% of heads at t=63, 37% at t=511). C2: the clamp(z-2d) edge has a -0.25*s inward bias. Stochastic rounding maps grid points to themselves and never reconstructs outside [-3,3]."
  objective: "Levels L={-3,-1,1,3}. y=clamp(U/s,-3,3), s=rf*c from the unchanged fit. l=min(2*floor((y+3)/2)-3, 1). r=(y-l)/2 in [0,1]. u=(P_t>>8)*2^-24 with quad's P_t=(t^2*0x9E3779B9 + t*psi) mod 2^32 and psi=H(H(key)^0xA5170001). z = l+2 if u<r, else z = l. Decode x=s*z, which is the unchanged nearest decode. E[x]=U and Var=4s^2 r(1-r); the variance is 0 when y is on a level."
  changed_choice: "1. The 2-bit encode replaces the subtractive rule with the rule above (kernel switch DM=3), on every width-2 head of HX1017. 2. The decode is the plain nearest decode: no phase and no hash. 3. One shared int32 encode count per row (4 B), replacing quad's 96 B of per-layer counts and 4 B of seed. 4. Widths stay at HX1017, with K3 KIVI g128, PW-S8 and the chunk path unchanged."
  incumbent_choice: "Nearest HX1017 rounds every 2-bit element to the nearest level each step and drops updates under half a step. Quad adds a fresh subtractive phase on every element every step and decodes z-2d with a clamp."
  example: "Element on level 1, scale unchanged. Untouched (y=1.00): nearest -> 1 (error 0); quad -> 1+U[-1,1] (variance 1/3); SR-q -> 1 (error 0). Small update (y=1.10): nearest -> 1 (0.10 lost every step); quad -> unbiased, variance 1/3; SR-q -> 3 with p=0.05, else 1 (unbiased, variance 0.19). Saturated element (y=3): quad -> mean 2.75; SR-q -> 3."
  predicted: "MATH 70 ± 4, ZebraLogic 80 ± 3 (fresh S2 items, HX1017 widths). Derived as follows. Cap rescue is kept near quad's (unbiased like quad). The ZebraLogic finished-accuracy drop shrinks from quad's -11.8 pp (97.52 -> 85.68, E-0170 fin) to at most -4 pp. Start from nearest HX1017's 66.24/78.21 (E-0169 p5). Replay gate before scoring: relative state error at t=63 at or below rtn's 0.3155, and at t=511 between quad's 0.4022 and rtn's 0.5683, with no divergence."
  rival_predicts: "If C1/C2 are wrong, the doubled variance on moving content makes SR-q no better than quad. Forecast for quad on HX1017: MATH 69 ± 4, ZebraLogic 72 ± 4 (DB7 deltas +16.29/+2.29 shrunk because HX1017 has fewer caps left; guess). SR-q would then be about 68/71. Nearest HX1017: 66.24/78.21 (measured)."
  falsifier: "ZebraLogic finished-answer accuracy under SR-q below 90%, or ZebraLogic not above nearest HX1017 (paired lower bound <= 0). The replay gate failing at t=63 (above 0.3155) also retires it before any scoring."
  control: "Quad on HX1017 widths: same hash, same counter, subtractive rule. Nearest HX1017 as the second arm."
  nearest_method: "Lost in Rounding (arXiv 2611.12127): conditionally unbiased SR for bf16 GDN writeback at a fixed width. Here it is used on a 2-bit grid with refit factors and a seedless quadratic-phase generator, chosen because grid points stay idempotent where subtractive dither is not."
  cost: "Build: one constexpr branch in patch170's encode, decode reuses rtn; torch oracle from dithlib170. About 22 added integer ops per element on encode only, against quad's 60 and iid's 41. Kernel step about 24 ms against rtn 21.0 and quad 29.6 (linear in measured op counts; derived). State arrays identical; bookkeeping 32 bits per row, inside HX1017's 512 B ledger slack. GPU-h: replay 0.2 plus about 7 per arm on MATH and ZebraLogic (E-0170 projection), under 64."
- name: "Per-head rounding mode by propagated variance (SR-q or quad)"
  cause: "C1 is retention-dependent. Subtractive noise of 1/3 per step accumulates as 1/(1-a^2) in slow heads that hold prompt bindings. SR noise grows with each head's real movement, which is large in fast heads, where SR costs twice the subtractive variance. G-0172 records heads at a<0.9 and a>0.999 in the same plan."
  objective: "For each width-2 head h, from forced replay on non-verdict calibration traces (E-0170 p1 cap_a, DeepScaleR) under SR-q: a_h = mean per-token decay; m_h = mean of 4r(1-r) over elements and steps; p_h = share of elements with |y|>=2.5. J_SR,h = m_h/(1-a_h^2). J_sub,h = (1/3)/(1-a_h^2) + (0.25*p_h/(1-a_h))^2. Mode_h = SR-q if J_SR,h < J_sub,h, else quad. No constant is tuned; locked before any verdict item."
  changed_choice: "1. Replay the HX1017 plan with SR-q on calibration traces and compute a_h, m_h, p_h. 2. Pick each head's mode by the rule above and freeze a 1-bit per-head table (491 bits, a compile-time constant, not stored per sequence). 3. The kernel reads the bit: SR-q heads decode plainly; quad heads compute the phase and decode z-2d."
  incumbent_choice: "Quad uses one rounding rule for every 2-bit head; nearest HX1017 uses nearest everywhere."
  example: "Slow head a=0.995, m=0.05, p=0.05: J_SR=5.0 and J_sub=33.4+6.25 -> SR-q (quad would pick subtractive). Fast head a=0.8, m=0.6, p=0.05: J_SR=1.67 and J_sub=0.93 -> quad (SR-q everywhere would pick SR). These values are illustrative; the real ones come from the step-1 replay."
  predicted: "MATH 71 ± 4, ZebraLogic 81 ± 3 (derived: SR-q's ZebraLogic repair, plus quad's lower variance kept on fast heads, where most of quad's late replay gain sits: 10-15% of it outside the 20 worst heads, E-0170 p1)."
  rival_predicts: "If retention does not set the damage, the mixed rule scores within ±2 pp of the better uniform arm (SR-q or quad on HX1017, forecast 70/80 and 69/72). Nearest HX1017: 66.24/78.21."
  falsifier: "Paired ZebraLogic difference to uniform SR-q at or below 0, together with the heads where quad beats rtn at t=511 in replay not being enriched in high a_h (ref_a.json joined with a_h)."
  control: "Uniform SR-q and uniform quad at HX1017 widths."
  nearest_method: "BReD (arXiv 2611.33951): block-shared subtractive dither with seed replay for EMA optimizer states, one mode for all blocks. Here the rounding mode is chosen per recurrent head from its decay and measured innovation size."
  cost: "Build: SR-q kernel plus a per-head mode bit and the replay statistics script (CPU-light, 0.3 GPU-h). Run time: SR-q heads at about 22 ops, quad heads at about 60; the kernel lands between 24 and 29.6 ms depending on the mix. Bytes as in SR-q. Scoring about 7 GPU-h per arm."
```

The step-1 causes this builds on are in `stage2/my_causes.md`.

Sources:
- [BReD: Block Replay Dithering for Stable Low-Bit EMA Optimizer States](https://arxiv.org/pdf/2611.33951)
- [Croci et al. 2022, Stochastic rounding: implementation, error analysis and applications](https://royalsocietypublishing.org/doi/10.1098/rsos.211631)
- [Efficient Quantization Training with Stochastic Rounding via Structured Subspace Randomness](https://arxiv.org/pdf/2610.36587)
- [Dither computing](https://arxiv.org/pdf/2102.10732)
