# E-0165: does the kept response to a past write price state widths differently? (K4 stage A)

p1: executor stopped before any work (no harness), 0 GPU-h (results/probes/p1.md). status: p2 done (stage A measured; K4 retired as the plan states it, PI decision pending)


## p2 (retry; harness built and run): stage A of the kept-response price
Full write-up: `results/probes/p2.md`. Cost about 3.7 GPU-h of 8. No accuracy; nothing committed.

- Setting: 12 non-benchmark cal76 traces (6 discovery, 6 untouched; split sha256 `350d27fc...e622f`), Qwen3.5-4B W4, K3 KV on the real 128-token path, frozen E-0163 codec (`ref163.step`, sha256 unchanged), 16 payload forks per trace, 512 steps, reads every 32; FP32 reference direction resolved in 53 % of cells (68 % at lags 32-128, 48 % at 160-512).
- HX1017 (primary): the frozen C_h pair (layer 17, head 16 3->2, head 27 2->3) is resolved better under C_h on the untouched traces (+2.7e-3, lower bound +0.7e-3) and resolved worse under Eq. 8 (upper bound -3.1e-3), but **not resolved against live C_w** (gain -5e-6, upper bound +1e-6) and fork MSE **agrees** with C_h in sign (+1.9e-3, bound [-5.8e-3, +9.7e-3]). Whole-plan replay does not rank it above HX1017 (-31e-6 [-70e-6, +7e-6], base 5.85e-3). Replay's own pick from the Eq. 8 / C_w menu on discovery is (10, 14, 12); no independent route picks the C_h pair.
- Rank correlation of C_h with Eq. 8 / C_w / fork MSE over 1,007 eligible pairs (untouched): -0.09 [-0.12, -0.04] / -0.005 [-0.08, +0.07] / +0.02 [-0.03, +0.13]. 63 pairs oppose all three with resolved signs, found after the fact on the same 6 traces (not confirmed).
- DB7 (second base): same reading (frozen pair (21, 1, 3): Eq. 8 resolved opposed, C_w and fork MSE opposed in sign but unresolved, whole-plan +7.6e-6 [-15e-6, +31e-6]).
- Reading fixed by the plan: no frozen pair with resolved signs against all three rivals -> K4 retired as stated. Caveats in p2.md ("What this does not show"): the sign test against C_w is weak by construction at this pair, and post-hoc opposing pairs exist but need fresh traces.
- Not done: no plan file written (step 6: the frozen pair did not stand); the plan files of the pair panel are in `results/gs15/plans*/manifest.json` with sha256.
