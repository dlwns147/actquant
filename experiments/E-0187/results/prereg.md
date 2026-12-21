# E-0187 stage-1 preregistration (frozen before any stage-1 output; smoke = gates only)

Question: does deferred commit reduce forced-window damage at equal bytes vs the deployed HX1017+quad (6,997,856 B), on all GDN heads?

Data: the E-0185 forced histories (T = 40 capped HX1017 MATH, S = 15 capped HX1017 JSON), t_b = 1024, window W_h writes (256 for all
but a few), forced along the history; all rows of a history in one job (HX jobs hx_00..06, plan HX1017; funded jobs fd_00..03, plan D4F.pt
sha a868ec39).

Measure: per history and arm, mean over window steps n in [t_b, t_b + W) of KL(EX || arm), EX = the HX job's exact-state row from the
deployed boundary state (stopq at t_b). Funded arms (R0F, D4F) are scored against the SAME HX EX distribution (saved full log-probs,
klx). Gain(arm) = KL(EX || R0) - KL(EX || arm) per history (positive = less damage), history bootstrap 2000, seed 0, within stratum.

Arms: R0 = HX1017+quad deployed (incumbent; = WB, which collapses: the allocator without buffer returns HX1017 exactly);
Z1 = codec-path control (torch re-encode every write); D4 = deferred commit p=4, PW queue kept, HX widths (+916,992 B: over budget,
diagnostic); Q9 = PW queue re-purposed as 8 pending 264 B slots, commit period 9, HX widths, boundary state encoded once at t_b
(6,997,856 B); Q1 = same layout/init, commit every write (no queue); D4F = D4 with funded widths (305 heads down; 6,997,856 B), deferral
from the first decode write; R0F = D4F widths without deferral (diagnostic).

Contest PASS(arm) iff in BOTH strata: gain >= 0.004 nats/step AND 95 % CI lower bound > 0. Contest arms: Q9 (equal bytes) and D4F
(equal bytes); D4F - WB = D4F - HX.
Readings (frozen): D4 fails -> the injection-count account fails for this implementation (block commits do not cut damage at p=4);
D4 passes and D4F fails -> funding by width costs more than deferral buys (follow-up: calibrated per-head replay-vs-width price);
Q9 passes -> equal-byte deferred commit inside the queue bytes beats the incumbent on the forced measure (stage 2 decides accuracy);
Q9 vs Q1 is NOT read as a 1/p law (review v2: it changes encode count AND removes the propagated fp8 branches).
Gates (from the smoke, before this freeze): G1 D p=1 == deployed bitwise; G2 independent replay parity (queue bytes, state, read)
for D and Q across commits and queue rollovers; reconstruction from stored checkpoint + tuples. Validity check on the main runs:
|gain(Z1)| < 0.002 in both strata, else the reenc path is not neutral and D4 / D4F / Q readings carry that caveat.

Predictions (executor, frozen):
- Z1: |gain| < 0.001.
- D4: PASS, T gain 0.008 - 0.015 (ideas' 1/p law: 0.75 x 0.0205 = 0.0154; I expect less because one block commit can carry a larger,
  read-aligned residual).
- Q9: PASS, T gain 0.008 - 0.016 (1/p law: 0.018; minus the one-time boundary encode and the fp8 pending values).
- Q1: gain < 0 in both strata (whole-state quantisation every write without the PW branches; GGA@4 vs GGA+PW gap in the literature).
- D4F: FAIL, gain < 0 (305 heads narrowed at 4.3x the allocator's cost).
- Per-head stats (descriptive only now): read error per head falls with p in D4 vs R0 for the majority of heads.
Latency: kernel microbenchmark (kbench187) is a screen only (review v2 (4)).
