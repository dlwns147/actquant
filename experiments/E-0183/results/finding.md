# E-0183 finding (DEVELOPMENT data only: 200 MATH + 546/150 Zebra items informed the B2 diagnosis and select candidates; a published-method comparison needs independent fresh items)

## What ran and what was stopped
Frozen before generation: results/frozen183.md sha256 f7d9eb6f5ef91de8c408dccaa8c5f017203f13616a1e3afc4bec955ad20b001f (plans, predictions, rules). Quad codec, W4, K3 g128, PW-S8, seed 162001, cap 16,384, E-0180 engine copy, gs15 RTX PRO 6000, 4 GPUs.
RAN (9 lines): HX1017 MATH200 + Zebra546; B2T MATH200 + Zebra546; C5q MATH200 + Zebra150; DB7T MATH200 + Zebra150; B2cT MATH200.
STOPPED by the coordinator's change of course (root-cause analysis only, 07:1x), never launched (14 lines): the 4 block hybrids H0_5/H6_11/H12_17/H18_23 and CTRL (MATH200 + Zebra546 each), B2old (both), B2cT Zebra150, HX1017 Zebra150. So predictions P1 (block localization) and rule R1 are NOT tested; the compensation control was never run. No Slurm used.

## Step A and ledger (0 GPU)
- Per-layer width diff (results/A.json): heads differing: B2 vs HX1017 359, B2 vs d7q (=DB7) 316, HX1017 vs d7q 229. B2 puts 32/32 heads at 2 bit in layers 8, 11, 14, 17, 20-23 and 28-31/32 in layers 2, 3, 13, 18-19; it gives layers 1, 6, 10, 12 (8-bit: 11, 12, 7, 17 heads) +66/+115/+168/+204 KB over HX1017. d7q stays within +-37 KB of HX1017 in every layer.
- B1 != B2c (25 heads differ); B1c == B2c exactly. So B2c was a never-scored plan; scored here as B2cT.
- Ledger (engine bytes_per_seq + 96 counters; all verified by ledger170.py, results/ledger183.json): HX1017 6,997,856 B; old B1/B2/B2c/DB7 6,998,368 B (512 B above). All compared plans re-optimized by exact-budget DP at T = 6,997,856: B2T (3 heads differ from B2), B2cT (3 from B2c), DB7T (3 from DB7), C5q, C5n (not scored), 4 hybrids, CTRL. Plan shas in results/frozen183.md. B2 needed re-optimization, so B2T is its own parent here; the old B2 rows are not used.

## Results (item-paired bootstrap, 4,000, seed 183, 95% CI; acc counts capped as wrong)
MATH 200 | acc | cap | finished acc (n) | vs HX1017 pp [CI]
- HX1017 80.5 | 15.5 | 95.3 (169) | (token-identical 200/200 to the E-0180 quad rerun = E-0178 rows)
- B2T 83.5 | 12.5 | 95.4 (175) | +3.0 [-2.0, +7.5]   (E-0178 B2: +7.0 [2.0, 12.0]; at the exact-total plan the gain is not resolved)
- DB7T 68.5 | 29.0 | 96.5 (142) | -12.0 [-18.0, -6.5]
- C5q 54.0 | 44.5 | 97.3 (111) | -26.5 [-33.0, -20.0]
- B2cT 21.0 | 79.0 | 100 (42) | -59.5 [-66.5, -52.5]; vs B2T -62.5 [-69.0, -56.0]

Zebra 546 | acc | cap | finished acc | solution retention all / finished
- HX1017 84.4 | 13.6 | 97.7 | 84.8 / 97.7
- B2T 24.7 | 21.4 | 31.5 | 25.8 / 31.5 ; vs HX1017 acc -59.7 [-63.9, -55.5], cap +7.9 [+5.1, +10.4], retention(all) -59.0 [-63.2, -54.6]  (reproduces E-0178: -61.7)

Zebra 150 (E-0180 draw) | acc | cap | finished acc | retention all / finished
- C5q 84.7 | 15.3 | 100 | 84.7 / 100 ; DB7T 68.0 | 20.0 | 85.0 | 68.7 / 85.0
- C5q - DB7T: acc +16.7 [+10.7, +23.3], retention(all) +16.0 [+10.0, +22.7], cap -4.7 [-9.3, -0.7]
- The frozen HX1017 Zebra150 line was stopped. Indicative reference only (not the frozen arm): E-0180 quad HX1017 rerun on the same 150 items/seed/engine (acc 81.3, cap 16.7, retention 84.0), and the HX1017 Zebra546 rows restricted to those 150 (acc 81.3, retention 82.0; different batch). C5q - E-0180 quad: acc +3.3 [-0.7, +8.0], retention(all) +0.7 [-3.3, +4.7], cap -1.3 [-5.3, +2.0]; DB7T - E-0180 quad: acc -13.3 [-20.7, -6.0], retention -15.3 [-22.7, -8.0].

## Frozen-rule outcomes
- R2 (C5q vs BOTH DB7T and HX1017): C5q LOSES on MATH vs both (vs DB7T -14.5 [-21.5, -7.5]; vs HX1017 -26.5 [-33.0, -20.0]). Not a cost candidate for the published-method comparison; the "no Zebra loss" test against the frozen HX1017 Zebra150 arm could not be computed (stopped); against the indicative reference C5q shows no Zebra loss (acc lower bound -0.7 > -3; retention and cap not worse by CI), i.e. C5q keeps format retention and loses on MATH by capping (cap 44.5 vs 15.5, finished acc 97.3).
- R1 (hybrid rescue): not run (stopped). P1/P2/P3: P2 holds (B2T Zebra retention 25.8%, below 40%; MATH gain +3.0, below the predicted +4 to +9, CI includes 0); P3: C5q does not beat HX1017 (predicted, probability 75%); Zebra retention within 10 pp of HX1017 (holds vs the reference); B2cT lies BELOW HX1017 by 59.5 pp, not between B1 and HX1017: it is as bad as B1 (23.5 in E-0178), i.e. B2cT ~ B1.

## Readings (scope: one seed, development items, MATH/Zebra only)
1. B vs its never-scored unit-sensitivity twin: B2T 83.5 vs B2cT 21.0 on identical MATH items and total bytes (-62.5 [-69.0, -56.0]): the per-layer boundary sensitivity S_l is what separates a good MATH plan from a catastrophic one, confirming the E-0178 +64 pp contrast with the previously missing B2c arm (B1 != B2c by only 25 heads, and both fail). The S_l-weighted plan's MATH advantage over HX1017 is modest at the exact total (+3.0, CI includes 0), while its Zebra retention loss (-59 pp) is large and exactly reproduced.
2. The deployed-total correction (512 B) moved only 3 heads per DP plan; it does not explain any contrast above.
3. Both label-gradient/Eq. 8 DP plans (C5q, DB7T) lose MATH against HX1017 through more caps, so a DP over these costs does not beat the hybrid incumbent; C5q is better than DB7T (+14.5 MATH, +16.7 Zebra).
Not answered (stopped): which layer block carries prompt-format retention; effect of the compensation set.
GPU-h: about 4.9 (9 lines, see jobs_remote.jsonl; 4 GPUs; ledger 0.1).
