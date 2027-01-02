I could only read `PROMPT.md`, so I haven't seen `findings.md`, the `side_q179u50*.json` spread files or `kern405.py`. The power numbers below are worked out by hand under stated assumptions, not from the saved spread.

**1. The fault that would make it unreadable, and the smallest repair**

- **Power.** The main readout is a yes/no per draw: did the text end by the wall? Assume the average per-item ended rate p gives p(1−p) ≈ 0.15, and that draws are nearly independent across arms. Shared seeds don't pair draws, because the rows drift apart token by token. Then:
  - The standard error of an arm's gap to E is about √(2·0.15/4/200) ≈ 1.9 points.
  - At 98.33 % (z ≈ 2.39), the confidence interval's half-width is about 4.6 points, which is more than M = 3.
  - Chance of detecting a 7.25-point gap: about 0.91. Chance of detecting a 3-point gap: about 0.20.
  - Showing "level with E" would need the interval inside ±3, and that is close to impossible at this size.
- **What follows.** "All within 3" and "W9 level" can't be shown. The most likely result is an unclear one, and the draft rule quietly turns that into "the −7.25 was draws". That bias toward no effect is the void.
- **Branches missing.** The draft gives no outcome for two cases: W1 and W9 both below E, or both above E.
- **Repair:**
  - State "level" as the 98.33 % interval lying inside ±M.
  - Make the main readout the paired log ratio of restricted-mean tokens to 12,288. It is continuous, so it has much more power. Keep "share ended by the wall" as a second readout.
  - Use 8 draws per item: about 32 runs and 24–36 GPU-h, which fits in the 105 left. Even then the yes/no interval is about ±3.3, so say in advance that M = 3 on the share is a guide, not a gate.
  - Recompute the variance from the `side_q179u50` spread before launch. If p(1−p) is ≤ 0.08, 4 draws may be enough.
  - Write out the full outcome table, including the two missing branches.

**2. Joined design vs a single one**

The joined design is better than my favourite single test (W9 vs E only). Its three arms form a valid L-shape around R1:
- R1 vs W1 changes only how the waiting writes are treated: kept as written, or re-coded at every write.
- R1 vs W9 changes only the fold/matrix cadence: every write, or once in 9.

One caveat: in W9 the fold and the matrix rounding happen together, so "the matrix" really means fold plus rounding at the same cadence. Say so in the write-up.

I would add nothing else and drop nothing. Run KOR logic after this, not now: it is a new task, and the user bars widening tasks before the rule is chosen.

**3. What would be ours afterwards**

- **W9 level with E and W1 off E:** the refusal was wrong, because W9 follows the model. PACE's rule then serves as the baseline. What is ours is the finding that every-write coding changes text length, plus judging state codes at matched length when widths fall.
- **W9 off E and R1 level with E:** ours is R1's rule of folding the oldest waiting write and rounding the matrix at every write.
  - ReplaySSM ([arXiv 2610.13778](https://arxiv.org/pdf/2610.13778)) keeps a high-precision checkpoint plus a buffer of recent inputs, and reads from a low-precision copy. I couldn't confirm that the 8-bit, fold-oldest-every-write rule is published, so a check of the full text is owed before claiming it.
  - I didn't check LeapQuant or PACE.
  - R1 also needs a width conversion before it can go to falling widths.
- **All arms within M:** nothing here is ours. Choose by content, using the counters.

**4. Verdict**

GO WITH the repair: an equivalence rule, the log-ratio readout as main, 8 draws (or a variance check), and the full outcome table.

VERDICT: GO WITH repair — make "level" an equivalence test with 8 draws and make the paired log-ratio of tokens the main readout, because at 4 draws the 98.33 % interval is about ±4.6 points against M = 3.

Sources:
- [ReplaySSM: Cache SSM Inputs, Not State (arXiv 2610.13778)](https://arxiv.org/pdf/2610.13778)
- [Tri Dao blog: ReplaySSM](https://tridao.me/blog/2026/replayssm/)
- [NVIDIA blog: ReplaySSM](https://developer.nvidia.com/blog/replayssm-rethinking-state-storage-for-faster-hybrid-model-decoding/)
