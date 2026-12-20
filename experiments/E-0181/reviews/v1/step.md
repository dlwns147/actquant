# E-0181 plan: cheap quad kernel (user 12-21 01:3x "quad 도 hardware, kernel 최적화 되지 않나? gs15 gpu 1개로 사이드로")
Fact (E-0170 p1): state kernels rtn 21.0 / quad 29.6 ms per decode step (+41 %), ~60 vs 0 added int ops per element: psi = two-round
lowbias32 hash computed twice (decode and encode), key hash 3, phase 2. Engine windows rtn 3,648 vs quad 2,768 tok/s (noisy, mixed rows).
Step A (bit-identical, no accuracy rerun): hoist t*t*phi to a per-launch scalar; compute psi once per element per step and reuse for decode
of t-1 and encode of t (phase of t-1 = P_t - (2t-1)phi - psi... or keep both from one psi); vectorize/fuse. Gate: codes and decoded states
bit-identical to the current quad kernel on the E-0170 oracle inputs (0 unequal) and an identical 2,136-token preflight generation.
Step B (only if A misses the target): cheaper psi (one-round hash, or 2-D R2 low-discrepancy psi = frac(i g1 + j g2 + l g3)), which changes
the codec -> forced replay gate (>= 20 % below rtn at 255/511, both captures, as E-0170) then a PoC (E-0178 200 MATH, 1 seed) vs quad.
Measure: kbench170 (24 layers, 256 rows, median of 20, GPU alone) and a 300 s engine window on the same fixed item mix for rtn, quad, new.
Target: state kernel <= +10 % over rtn. One gs15 GPU, side task.
