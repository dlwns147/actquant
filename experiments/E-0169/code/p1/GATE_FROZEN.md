# E-0169 p1 non-verdict gate, frozen before the first run (file written before gate169.py was executed)

Inputs: the E-0159 capture `/SSD/actquant_rloop/E-0159/cap/cap_a.pt` = 4 forced ZebraLogic decode traces (item ids 301137, 303653, 303928, 301641: E-0159 development items, in no E-0169 verdict, calibration or selection manifest), all 24 GDN layers, plan DB7 (`/SSD/actquant_rloop/E-0168/plans/plan_DB7.pt`, 491 width-2 heads of 768), decode steps 0..T-1 with T = 512 from the prompt-end state S0, recorded q k v a b as inputs (forced: the model is not run).
Arms, each its own free-running chain from the same O0 = reference fit of S0 and an empty queue: DB7 (ref163 step, 8 slots), carry (B1: width-2 heads 7 writes + carry slot), control (same, carry factors replaced by seeded random-sign unit factors at the carry's sigma).
Definitions (width-2 heads only; sums over layers, items, steps, heads):
 - U = A(X+C) + W (the tile that is encoded), X' = decoded encode of U, C' = stored decoded carry (0 for DB7), injected error Pi = X' + C' - U.
 - Dead-band set Z_t = elements whose code in Q(U) equals the code in Q(A(X+C)) (the queued write W does not move the code there).
 - **Lost evicted-write energy LEW = sum over steps, heads and elements in Z_t of Pi^2.**  Total injected energy TIE = sum of Pi^2 over all elements (reported).
 - Gate statistic: reduction = 1 - LEW(carry) / LEW(DB7).  Threshold 50 %: reduction < 50 % -> the carry pair is dropped (reported as a result).
 - Reported, not decisive: LEW(control)/LEW(DB7), TIE ratios, write energy sum |W|^2 and the fraction of elements of W in Z, and the relative error ||X'+C'+queue - S*||^2 / ||S*||^2 of the logical state against the exact fp32 delta-rule state S* at t = 63, 127, 255, 511.
No benchmark item and no accuracy enter the gate.
