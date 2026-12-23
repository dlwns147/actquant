# E-0192 (lab investigation)
- Question: Is the weak update of a state write (small changes lost inside the rounding step) what makes equal-byte width plans fail long reasoning, and does removing it alone bring every plan to the exact model?
- Goal line: best state mixed precision with an own, benchmark-free cost model (G-80), at equal measured memory with better long-generation accuracy
- Budget: 24 GPU-h
- Opened: 2026-12-23 23:38

## Notebook
2026-12-23 23:40 Partner p1 read whole, both points taken (plan.md amendments): the old gate would have passed the HX collapse; DB7 needs its text checked, not only its closing.
- 2026-12-23 23:40 run E-0192-r1 started (1 GPU x 0.3 h, code e3b0c44298fc1c14): step 1: law of one write with only the weak update compensated, W5S_ou
- 2026-12-23 23:40 run E-0192-r2 started (1 GPU x 0.3 h, code e3b0c44298fc1c14): step 1: law of one write with only the weak update compensated, HX1017_ou
- 2026-12-23 23:40 run E-0192-r3 started (1 GPU x 0.3 h, code e3b0c44298fc1c14): step 1: law of one write with only the weak update compensated, DB7_u1
- 2026-12-23 23:40 run E-0192-r4 started (1 GPU x 0.8 h, code e3b0c44298fc1c14): step 2 free W5S widths, only the weak update compensated, seed set 0
- 2026-12-23 23:40 run E-0192-r5 started (1 GPU x 0.8 h, code e3b0c44298fc1c14): step 2 free W5S widths, only the weak update compensated, seed set 1
- 2026-12-23 23:40 run E-0192-r6 started (1 GPU x 0.8 h, code e3b0c44298fc1c14): step 2 free HX1017 widths, only the weak update compensated, seed set 0
- 2026-12-23 23:40 run E-0192-r7 started (1 GPU x 0.8 h, code e3b0c44298fc1c14): step 2 free HX1017 widths, only the weak update compensated, seed set 1
- 2026-12-23 23:40 I had put 12 jobs on the queue, over the limit of 8 I keep; r4-r7 (free runs, still pending, no output) cancelled, resubmitted as places free.
- 2026-12-23 23:44 run E-0192-r8 started (1 GPU x 0.8 h, code e3b0c44298fc1c14): step 2 free W5S_ou seed set 0
2026-12-23 23:44 Prior k1 read whole; paper 2612.29580 (Cannot Forget, Cannot Stop, 17 Dec 2026) read in full text through a reader. PARTLY ANSWERED, and much of it: on Qwen3.5-4B / 9B and others at bf16, nearest rounding stalls updates below half a step; skipping only those in fp32 reproduces the overrun, stochastic rounding of only those repairs it; in Gated DeltaNet it is the DECAY (0.99 of the effect), not the write; finished-answer accuracy does not change, many overrun texts already hold the answer and re-verify. Remedies there: stochastic rounding, or an fp32 scale per head that carries the decay so only the write is rounded.
 MY FAULT: this paper was in E-0191/facts.md (lines 23, 30) and in two idea answers. I nevertheless told the user on 12-23 evening that it is open which error keeps long reasoning from ending, and presented the finding as ours to show. Corrected to the user.
 WHAT IS THEIRS: stalled updates -> does not stop; answer found and re-verified; decay as the culprit at bf16; repair by unbiased rounding. WHAT IS NOT IN IT: integer 2-8 bit states with per-head widths; equal-memory comparison; why equal-byte plans rank against their output error; a width cost from the lost update; KV.
 SO the question of E-0192 is narrowed to: does this known loss explain the RANKING of equal-byte low-bit plans (and what width cost follows)? The compensation is a probe, not a method. Baselines that must be beaten or used: stochastic rounding of stalled entries; decay carried in the scale (fits our per-head step size).
 Added to step 2 (forced text, W5S widths, 0.25 GPU-h each, same rule as E-0191 step 19): ub = only b (decay change), uc = only c (entering write): is it the decay also at low bit? Forecast: ub carries most. If ub passes and uc does not, 'decay in the scale' is the natural repair.
2026-12-23 23:45 Partner p2 read whole, taken: lawtab.py now refits BOTH raw grams with one procedure and the fixed head mask of mkcmp.py; heads left out are listed. My first table compared clipped with unclipped fits.
- r160 of E-0191 (forced text, HX1017 fully compensated): ordinary windows -10.5 [-11.2, -9.8] nats per 64 tokens against HX1017: general damage on any text, not an ending fault; the collapse of HX is the correction's.
