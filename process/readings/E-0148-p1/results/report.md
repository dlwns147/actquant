# E-0148 p1 report (csx1 cheapest checks A2, A3) — status: done

**Answer: A2 holds, A3 fails → csx1 is not predictive at block scale; stays PARK (no allocation use, no constrained DP next).**

## Differs from / same as the derivation
- Same: step-3 constructed input through the real `_gga` (fq140, both FAST modes): c = 0.81884765625, 8192 moves up / 0 down, energy ratio 1.42045, norm ratio 1.192 (derivation: 0.81885 / 8192 / 1.42 / 1.19).
- Same: L + H^eff + F + N identity closes at 1e-15 relative on 4,095 real L22 h16 writes at 2 and 3 bit (algebraic given recorded Z,r,z0,c,z). Replica vs real kernel: codes equal in 100% of writes, relative output error median 7.6e-8, max 3.9e-4 (c half-bit flips in a few columns; c half bits match 99.98% of columns on average, min 96% / 92%).
- Differs: the early-block intervals do not hold later. 2 bit: block sums G grow 6 → 9.5e7 across the 15 blocks; first-half interval [6.2, 681]; 0/8 later blocks inside; verdict undecided; R crosses τ = 10 at t = 1557 (inside the fit half), R_end 8,831. 3 bit: 1/8 later blocks inside (12.5%), first-half verdict "pass" but R rises to 20.3 in the second half (t = 3487 first > 10, R_end 33.1) → false pass.
- Differs from the brief: step 1 ran on GPU 1 (one tiny program) because the Triton interpreter cannot run `_gga`'s runtime `if b == 2` branch.

## Rule applied (decided before the run)
A2 held and later-block coverage was 0% / 12.5% (< 90%) with a verdict mismatch at 3 bit → "csx1 not predictive at block scale; stays PARK."

## Method
Input: WikiText-2 train rows from 20100 (30,433 chars, results/wt_window.txt), first 4,096 tokens forced as decode (prompt 15 tokens, trace replay, solo, K3/DB7 as run142), L22 h16 width set to 2 or 3, rest of plan_DB7 unchanged. Hook `code/hook148.py` captures per write the stored state, PW queue and head inputs; `code/ana148.py` recomputes Z and the GGA factors (torch replica of `_gga`) and the terms L, H^eff, F, N, K, V, C, J, s, R in float64; `code/a3_148.py` does blocks of 256 (15 blocks, fit on the first 7, test on the last 8), theorem-3 verdict from first-half intervals (B^± built from m·G^± + prefix bounds + C bounds, s from first-half range, w_min/w_max from the plan).
Limits: one window, one head, intervals are [min,max]; the reference S_t is a float64 rebuild from the captured inputs (A1), not a separate fp32 run. GPU time ~4 min total (two ~50 s replays + startup).
Files: results/probes/p1.md (Korean), a3_summary.json, ana148_b{2,3}.json (per-write terms), a2_unit.out.
