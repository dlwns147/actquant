# Consult: what SOLUTION follows from the E-0185 mechanism, given the predictability result
Setting: Qwen3.5-4B hybrid, GDN state per head 128x128 re-quantised every token (HX1017 widths 2-8 bit, PW-S8 codec with an 8-write fp8
queue, quad subtractive dither on 2-bit heads), deployed bytes 6,997,856; FP32 state is +8.3 pp accuracy [4.0, 12.6] on 350 dev items
(half caps, half finished-wrong; Zebra +13.3, MATH +4.5 n.s.).
Mechanism (finding_exp1.md + later): per-write residual's projection on the FUTURE-read subspace (rank 8 of next 64 transported reads,
~3 % of residual energy) carries ~87-97 % of forced-window KL damage vs equal-energy random; in-codec fold of that component (matched energy)
beats random/unread folds in both strata (T +0.019, S +0.014 nats/step); one-shot removal does nothing; repeated removal needed.
Predictability (r51/r52): no write-time basis reaches the oracle: recent-64-query (causal) 0.82 capture, pooled static per-head bases
0.80-0.86, EMA 0.83, effective-query r=Aq static 0.80-0.85, prompt-query SVD (SQuat-style) 0.73-0.78 vs oracle 0.95; overlap with the
oracle subspace only 0.43-0.59; causal basis removal gave ~0 KL in Exp 1 and in-codec. So the decisive error seems to be write-specific.
Also: write-time prices (e2, STEPQuant omega, causal, Fisher, oracle) all fail a plan-level test (they rank later-layer width W c above
layers-10-14 width W+, opposite to measured rescue).
The PI answers separately, blind. Answer in Korean, plain terms, real links for priors.
Give: (1) 3-4 candidate solutions that do NOT need the future read direction at write time, each derived from the mechanism, e.g.
(a) read-time correction: keep a compressed record of recent residuals and correct o = S^T q at read when q is known (how much memory, which
compression keeps q-projections: random sketch, low-rank, the PW queue extended), (b) deferred/lazy quantisation: hold writes unquantised
until their read pattern is seen, (c) full or partial error feedback (Joint KV+State style) and what it costs in bytes, (d) anything better;
for each: expected effect size from our numbers, byte cost at equal memory, kernel cost, nearest prior; (2) whether our earlier 'oracle'
could be partly an artefact of using the very reads that are then scored (circularity) and a cheap test to rule it out; (3) your
recommendation of ONE next experiment with a frozen pass rule, and how it connects to beating HX1017+quad and GGA/STEP/PACE at equal bytes.
