# E-0187 plan: deferred commit as the mechanism-derived fix (consult 1221-2330-solution; compare.md)
Mechanism (E-0185): damage = repeated per-write re-encode error landing in the future-read subspace; one-shot removal does nothing; the
decisive read direction is write-specific and not predictable at write time (r51/r52). So reduce the NUMBER of re-encode injections instead
of predicting their direction: commit (re-quantise) the state every p writes; between commits keep the last committed quantised state plus
up to p-1 bf16 (k, v, a, b) inputs per head and replay them at read (exact for the intermediate tokens). Nearest priors: PACE (periodic
writes / buffering), GGA PW (8 fp8 pure writes; HX1017 still re-encodes the old matrix every step).
Arms (all at exactly 6,997,856 B measured on the deployed layout, buffer bytes counted): HX1017+quad (p=1, incumbent); D_p: commit period
p on ALL 24 GDN layers, funded inside the width DP (Eq. 8 DP / our donor rule over all heads, not a layer list) with p fixed in advance from
byte arithmetic (p=4 primary; p=2 only if p=4 does not fit); WB: same bytes spent on width (DP with no buffer). No layer subset chosen by hand.
Gates: p=1 path bitwise = deployed; unquantised replay = GDN reference numerically; decode latency +10 % max (same GPU, batch).
Stage 1 forced (existing E-0185 T 40 + S 15 histories, 256 writes): pass = D_p - HX KL reduction >= 0.004 nats/step with paired CI > 0 in
both strata AND D_p - WB CI > 0 in both strata.
Stage 2 (only if stage 1 passes): free generation, fresh items (not dev, not E-0185 panels), MATH + Zebra, cap 16,384, paired seeds:
D_p vs HX1017+quad, WB, GGA+PW, STEP, PACE at equal bytes; accuracy verdict with multiplicity-corrected 95 % lower bounds; caps and
finished-wrong reported separately (dev headroom: +8.3 pp, half each).
Budget 24 GPU-h; gs14 first, Slurm L40S/RTXPro6000 overflow, no gs15.
