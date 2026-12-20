# E-0183 FROZEN before any generation (2026-12-21 ~07:xx KST)

## Deployed total and plans (engine ledger = ledger170.py bytes_per_seq under quad DM1 + 4 B x 24 layers counters)
T = 6,997,856 B deployed (engine arrays 6,997,760 + 96) = HX1017's. Earlier DP plans (B1, B2, B2c, DB7) were at 6,998,368 B (512 B above HX1017): B2, B2c, DB7 are re-optimized at exactly T (exact-budget DP, same costs); B2T differs from the old B2 in 3 heads, DB7T from DB7 in 3 heads, B2cT from B2c in 3 heads. B2old (6,998,368) is scored as a bridge only.

| plan | by() B | engine arrays B | + counters = deployed B | sha256 | heads != HX1017 | heads != B2T | hist 2/3/4/6/8 |
|---|---|---|---|---|---|---|---|
| HX1017 | 6,997,856 | 6,997,760 | 6,997,856 | 2bfaa41a07a2128ed73962f20735ec9d87107b3ca05a74e97d8ca1905c0e3fc5 | 0 | 358 | 421/163/98/68/18 |
| B2old | 6,998,368 | 6,998,272 | 6,998,368 | 96960de941eb6e5154ab7f1e34cc26e01d8f59496d4d70f0c3106287a0b195d3 | 359 | 3 | 539/87/35/52/55 |
| B2T | 6,997,856 | 6,997,760 | 6,997,856 | bee6f3275c5cfa450dd01a4e43c258b1dac2153bb624bc2d66a577b2cbea48a6 | 358 | 0 | 541/84/36/52/55 |
| B2cT | 6,997,856 | 6,997,760 | 6,997,856 | 7a551e337ee1a801b4e2753b16c440be5a3cf6851cef96430b05da5d73c9ee62 | 343 | 417 | 381/264/50/24/49 |
| DB7T | 6,997,856 | 6,997,760 | 6,997,856 | 970b887927251caeed25aefee42daf4f2b576b29c9ae62ec656641d82b5c39a4 | 232 | 316 | 493/66/114/76/19 |
| C5q | 6,997,856 | 6,997,760 | 6,997,856 | 665c4d352524a487f027577fd2316b4a15b84f741d4e7d0e2915d480cbf901b3 | 333 | 383 | 357/245/96/47/23 |
| C5n | 6,997,856 | 6,997,760 | 6,997,856 | dc3b739da91fe26ee36d4a563a2021b6dfc0094857d38e1992dce5a10fd996e8 | 344 | 386 | 405/189/96/52/26 |
| H0_5 | 6,997,856 | 6,997,760 | 6,997,856 | d0831ab403977c14ba97b430b0d031f525c115b95b94eadf5ccf3fff496af329 | 251 | 173 | 541/72/43/68/44 |
| H6_11 | 6,997,856 | 6,997,760 | 6,997,856 | f418beecdaa773b9a31c63cdb2da0f0966cc99bd00f01ee74e16ac6c5d7032cc | 228 | 226 | 493/130/51/42/52 |
| H12_17 | 6,997,856 | 6,997,760 | 6,997,856 | fc65425df46588d7917ce02c8c45a8bbf5a655b918f50c8a496ce09cbc177bb8 | 265 | 125 | 493/116/61/57/41 |
| H18_23 | 6,997,856 | 6,997,760 | 6,997,856 | 2b7e32155acd5f09bee031da060bbae637a2191dd7b65c06f4efcac2feffbcff | 311 | 73 | 509/120/35/54/50 |
| CTRL | 6,997,856 | 6,997,760 | 6,997,856 | 401d8d2b03af3071ce43fc61d26a8f6916a843a07cc464c22587b2dec7004659 | 336 | 182 | 525/110/33/38/62 |

Plan files /SSD/actquant_rloop/E-0183/plans/<name>.pt (template DB7.pt; its per-head w identical to HX1017.pt, checked). Builder code/mk183.py; plans183.json in this folder.

Costs: B2T = exact DP over B2 cost (E-0178 cost_fit.npz 'B2'); B2cT = same on 'B2c' (flat, unit sensitivity); DB7T = Eq. 8 (calib152 cost, ALPHA); C5q = C5 label-gradient cost (E-0179 agg3 cost3.npz c5, quad-priced columns 2q,3,4,6,8), C5n = nearest-priced columns (2n,3,4,6,8): recorded and ledger-checked, NOT scored (C5q is the DP over the quad-priced table, matching the quad deployment).
Step A: B1 != B2c (25 heads differ; B1c == B2c exactly, 0 differ) so B2c (as B2cT) is scored in C.

Hybrids H<block> = B2T with HX1017 widths on all 32 heads of layers in the block, then the byte difference repaired on heads OUTSIDE the block by a frozen deterministic greedy on the B2 cost per byte (single menu-step moves, moves that would overshoot skipped; remainder fixed by an exact DP on up to K untouched low-marginal heads). Restore byte delta (B2T block - HX block): 0-5 -233,728; 6-11 +235,520; 12-17 +64,768; 18-23 -66,560 (sum 0). Compensating heads changed: H0_5 88, H6_11 92, H12_17 30, H18_23 29.
CTRL (one compensation-only control, nothing restored): the compensation moves of the two largest-|delta| hybrids (shave 233,728 B outside layers 0-5, add 235,520 B outside layers 6-11 on untouched heads) + exact net fix (-1,792 B); 182 heads differ from B2T. It carries MORE compensation than H12_17 / H18_23 and the same sign/size as H0_5 / H6_11. Limitation (stated): one control cannot be byte-matched to four different compensation sets.

## Scoring protocol
quad codec (E-0180 env170_quad.sh), W4 awqclipstd, K3 g128, PW-S8, seed 162001, cap 16,384, E-0180 engine copy via queue_score170 pattern (queue.txt sha256 e727ed60e3e1fb6e90937ada535963379798dac5179d1f2c3ef1914eb7337961), same engine/batch per task for every arm: MATH 200 (E-0178 PoC set, sha 1524d5ca...), Zebra 546 manifest (B panel: HX1017, B2T, B2old, H0_5, H6_11, H12_17, H18_23, CTRL) and Zebra 150 (E-0180 draw random.Random(0).sample of the 546; C panel: HX1017, C5q, DB7T, B2cT; B2T/DB7T also scored here for the B-C bridge only through the 546 rows). Earlier rows are not reused; HX1017 on MATH200 is token-checked against E-0180 quad rerun (expected 200/200 identical). Metrics: accuracy (capped = wrong), cap rate, finished accuracy, Zebra 'solution' retention (tasks99.zebra_score 'parsed') among ALL items and among finished. Paired item bootstrap, 4,000 resamples, seed 183, percentile 95% CI. DEVELOPMENT DATA ONLY: these 200 MATH + 546/150 Zebra items informed the B2 diagnosis and now select candidates; a published-method comparison needs independent fresh items.

## Written predictions (before generation)
P1 (block localization): the block where B2T removed the most width is 0-5 (171 bits over 66 heads vs 6-11 88/44, 12-17 91/62, 18-23 49/44). Prediction: H0_5 closes >= 50% of the Zebra retention(all) gap between B2T and HX1017; H6_11, H12_17, H18_23 each close < 25%; CTRL retention(all) within 10 pp of B2T's. If no hybrid closes >= 25% the retention loss is distributed over blocks (no single block).
P2: B2T reproduces the E-0178 profile (MATH above HX1017 by +4 to +9 pp; Zebra accuracy below 40, retention(all) below 40%); B2old ~ B2T (3-head difference).
P3 (C panel): C5q DP does not beat HX1017 on MATH 200 with CI lower bound > 0 (my probability 25%); it keeps Zebra retention(all) within 10 pp of HX1017 (probability 50%) because C5 was measured on template+W4 traces; B2cT (flat, never scored before) lands between B1 (-57) and HX1017 on MATH (probability 70%), so the +64 pp 'B2 vs B1' contrast was mostly the S_l factor only if B2cT is also far below B2T.

## Frozen decision rules
Bootstrap pairs = same item ids. Zebra retention rows: parsed flag among all rows / among finished rows.
R1 (hybrid rescue, plan rule, F1/F4): hybrid X 'restores retention' iff (a) retention(all) paired diff vs B2T has CI lower bound > 0 AND (b) retention(all) vs CTRL paired diff lower bound > 0 (otherwise the effect is attributed to the compensation) AND (c) retention among finished >= 95% of HX1017's and retention(all) point estimate >= 95% of HX1017's AND (d) cap rate not above HX1017's by CI (CI of cap diff does not lie entirely above 0) AND (e) MATH paired diff vs HX1017 lower bound > 0. (a)-(d) without (e) = retention restored without MATH gain; a rescue names a candidate BLOCK only, not heads.
R2 (C5 vs BOTH DB7T and HX1017; screening toward G-80, no published-method claim): C5q 'advances' iff MATH paired diff lower bound > 0 vs DB7T AND vs HX1017, AND no Zebra loss vs HX1017: paired Zebra(150) accuracy diff lower bound > -3 pp AND retention(all) not below HX1017's by CI (the CI of the paired difference does not lie entirely below 0) AND cap rate not above HX1017's by CI (the CI of the paired difference does not lie entirely above 0). 'Loses' iff the MATH paired upper bound < 0 vs either. Everything else = unresolved. The same Zebra test is reported against DB7T. B2cT is a reported contrast, not a candidate.
Note: with 150 Zebra items a lower bound > -3 pp is only reachable when the arms are nearly item-identical; an unresolved outcome is expected to be common and is reported as such.
