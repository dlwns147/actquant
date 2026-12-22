# E-0187 facts for the ideas round (2026-12-22): how does state error become a wrong or unfinished answer?
User direction (12-22): find the root cause, no more one-by-one swaps of head groups; continue the state-error line. Do NOT propose width / head-group swaps.
## Known chain and the broken link
- Each write leaves a quantisation residual. Its component along directions that future queries read (rank 8 of 128, 3.2 % of energy) carries 85-97 % of the
  forced-window KL (E-0185, E-0186; also Mamba-2 and 9B models). Equal-energy random removal does nothing.
- Deferred commit Q9 cuts that read error by width 2 bit 0.94x, 3 bit 0.66x, 4 bit 0.46x, 6 bit 0.25x and halves forced KL, yet accuracy does not improve
  (HX 83.8, Q9 82.0, exact 92.4, 634 fresh items). So forced KL on a correct text does not predict free-generation failure.
- Failures are caps, not wrong answers: caps exact 7.4 %, HX 14.5 %, Q9 17.8 %; finished-wrong 0.2 / 1.7 / 0.2 %.
- All heads at 8 bit (about twice the memory) recovers it: acc 90.7, caps 8.8 %. So the cause is state error, not the kernel or the sampler.
- Mean length HX vs exact: Zebra 7,427 vs 5,851; MATH 7,949 vs 7,967 (n = 88). Longer reasoning is a Zebra finding only.
- On local probes HX closes (</think>) more readily than exact, so a suppressed closing token is not the main cause.
- E-0186 addendum C (running): do residuals of successive writes cancel in what is read, and does a removal destroy that?
## Material that exists (no new GPU needed to read it)
Full free-generation texts for HX, Q9, exact, all-8-bit on the same 634 items and seeds (/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0187/out: s2, ex, s5), graded.
Zebra has a gold grid and explicit clues, so a statement in the text can be checked against the clues and the gold.
## Asked
The mechanism between read error and the unfinished text: what does the model get wrong at the moment it reads a corrupted state (a wrongly recalled clue,
a lost deduction, a repeated check), a measurement that would prove or kill it, and the state quantity that would then be the right target of a codec / cost.
# UPDATE 2026-12-22 22:10 (supersedes "Asked" above)
- 6a (exploratory, 546 Zebra texts): HX's extra length is repetition of cells already right (+46 per text), not wrong facts (14.1 vs 14.0); 2/3 of it comes after a right grid.
- 6b (frozen, 80 items x 3 seeds, same forced text to the solved grid, tokens to </think> up to 8,192): HX 4,517, exact 3,577. Later writes (HX - ST) +1,422 [1,091, 1,743];
  GDN error stored at that point (ST - SW) -485 [-760, -205]; KV history +3 [-246, 247]. ST = the deployed state with its error, exact updates afterwards: closed 99.6 % (HX 88.8 %).
  So error that KEEPS ARRIVING lengthens the text; error already stored does not.
- Q9 (one commit per 9 writes, each about 5.9x larger, forced KL halved) is no shorter. Not yet run with the 6b design.
- Prior work: the scale runaway and its removal by an fp-state scale (arXiv 2610.15139); RTN errors of successive writes reinforce, stochastic rounding removes the cross terms in expectation
  (arXiv 2611.01864 Prop 3); overthinking after weight PTQ (2606.00206). No published link found between recurrent-state re-encoding and post-solution length.
- Bounds: same ~7 MB per sequence; benchmark-free cost; no width swaps by head group; sampler fixed.
## Asked now
1. The mechanism: why does arriving error, but not standing error of the same state, keep the search going? Separate at least: size of the new error, its changing at every write (a moving
   readout), its accumulation over the next thousands of tokens, and noise at decision tokens. Give the cheapest test that kills each.
2. Only if the mechanism allows it: a write rule at equal bytes that removes that property, with the nearest published method and what differs.
