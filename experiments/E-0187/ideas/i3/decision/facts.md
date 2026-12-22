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
