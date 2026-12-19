# Question (from the PI, not the user): which computation is the reference in "exact packed codec-oracle parity"?

The plan in force (results/plan.md, S1-S3) asks for zero same-input mismatches between the packed engine and the codec
oracle before the 7 MB accuracy contest. E-0159 and E-0161 took the older scored path (fq125) as that oracle. The
records leave open whether it is the right one. Please decide what the reference should be, and what S2 must then show.

Facts, with files:
- E-0161 p1: from the same logical state and queue, the first unequal quantity is the tile before encoding. Error against
  a float64 evaluation of the same formula: packed at most 3.7e-23 on the worst head (4.9e-8 on an ordinary 8-bit head),
  scored 3e-8 to 1.35e-7. The encoder gives equal codes for equal tiles in every case run.
- E-0161 p1: the scored path stores the fp32 sum of the old state and the write queue and recovers the old state by
  subtraction; the packed path keeps old state and queue apart.
- E-0160 p1 section 2: the public repository's PureWrite also keeps the old state and the queue apart; on STEP, the path
  that subtracts differs from the repository step in 2.6 % of head-steps (> 1e-2), a path that stores them apart in 0.24 %,
  the repository's own two codecs from each other in 0.10 %.
- E-0161 p1: second class, 1-6 fp8 queue bytes unequal in a few heads (state difference up to 9.2e-3 relative); which
  side is closer to float64 there was not measured.
- E-0161 p1: one-step layer output unequal in 1 of 32,768 bf16 values. Closed-loop effect on answers not measured there.
- E-0126 p11: packed engine minus scored path, MATH, 120 items x 2 seeds, four plans: -1.7, -0.8, +0.4, +3.8 (SE 2.7-3.1).
- E-0161's packed-against-float64 check covers DB7 and b, d cases at chosen steps, not all seven plans, not a whole chain.
- All accuracy numbers so far (E-0156 included) come from the scored path.
Options seen in the records: (1) fq125 stays the reference; (2) the published formula evaluated in float64, with the
repository's separate storage, is the reference and the packed engine must meet a stated bound; (3) both paths are run
through the contest; (4) something else.
