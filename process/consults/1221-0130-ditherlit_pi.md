# PI answer (before reading Codex), consult 1221-0130-ditherlit
1) Known: subtractive pseudo-random dither with regenerated noise = Roberts 1962 (picture coding); theory Schuchman 1964, Gray & Stockham
   1993; nonsubtractive penalty Wannamaker 2000; universal quantization Ziv 1985 / Zamir-Feder 1992, learned compression Agustsson-Theis 2020;
   shared-seed dither in federated learning (UVeQFed). Second-order Weyl sequences frac(n^2 a) equidistribute (Weyl 1916). Golden-ratio
   nonsubtractive dither for SSM state: 2609.39185. I know of no paper with subtractive dither on a re-encoded recurrent state; unverified.
2) New (candidate): applying subtractive regenerated dither to a state re-encoded every write (feedback), and a phase whose per-write
   increment varies (quadratic), measured better than iid subtractive (+4.4/+6.0) and than linear (diverged). Not new: subtractive
   dither, regeneration from a seed, Weyl sequences. Defensible claim: "a zero-byte time schedule for subtractive dither in recurrent
   state writeback, with the re-encoding argument", only after a real search.
3) Mechanism: re-encoding a nearly unchanged value: the rounding residual depends on frac(d_t - d_{t-1}); linear phase -> constant
   increment -> same residual each write -> bias integrated by slow gates -> drift (matches E-0170 divergence). Quadratic -> increments
   (2t+1)phi + psi form a Weyl sequence -> residual partial sums bounded by discrepancy (O(log N) per Koksma), iid -> random walk sqrt(N).
   Test: per-element running mean of re-encode residuals on forced replay, slope vs N for linear / iid / quad.
4) Cheaper phase: psi from a 2-D R2 sequence over (i,j) plus layer/head offset (2 multiply-adds) instead of a two-round hash; hoist t^2 phi.
