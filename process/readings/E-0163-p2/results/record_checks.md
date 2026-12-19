# Record checks made after the two calls (facts, no GPU)

1. The single entry of unexplT.txt, recomputed in IEEE fp32 (numpy) from the logged x = -8.618528372608125e-4, row factor 0.0286712646484375, column factor 0.0150299072265625:
   - float64 x / (r c) = -1.999999864924371
   - fp32 quotients, (x / r) / c = -1.9999998808 -> code -1 (the reference's code)
   - fp32 reciprocal products, (x * (1/r)) * (1/c) = -2.0000000000 -> code -3 (the packed engine's code)
2. `code/st163.py`, two-bit branch of `classify`: `(lo.abs() <= 2) & (hi.abs() >= 2)` with lo, hi = min(ya, yb) - 8u|y|, max(ya, yb) + 8u|y|, or the same test on ya, yb without the 8u band. For negative y near -2, lo is the more negative end. The frozen text (E-0163-reference.md, last section) states the code bound as 8 u with the boundary |y| = 2; item 3 of the list before it says a reciprocal product "can differ from the quotient by 1 ulp".
3. Origin of "at least 6,000 tok/s per RTX PRO 6000": the user's recorded words (D-100, 12-14) are "kv state joint 패킹 커널 최적화도 진행해 slurm 으로 하든가 gs15로 하든가" (continue optimizing the joint KV + state packed kernel too, on Slurm or gs15). The number and "optimize toward >= 6,000 tok/s" stand in the PI's reading of that entry; later merged directives and the plan repeat it as ">=6,000".
4. Calls of plan step S2 used: 3 of 3 (E-0163 p1, p2, E-0164 p1). GPU-h used in S2: about 2.9 + 1.6 for the last two.
5. Plans with 16-bit pivot heads: G7 in the 7 MB set (32 heads); STEP579, GGA579 (32 each), DP579 (10) in the 5.79-bit set.
