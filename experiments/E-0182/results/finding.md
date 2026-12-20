# E-0182 finding: benchmark-free width costs vs measured missing-exit / required-key loss (quad codec, Qwen3.5-4B, equal-byte swaps around HX1017)
Scope: root-cause diagnostic only (coordinator 12-21: no escalation, no superiority claim vs published methods). 1 seed (182001), 200 fresh non-benchmark items (160 DeepScaleR math + 40 programmatic JSON-answer prompts), cap 16,384, quad DM1, W4 awqclipstd, K3 g128, PW-S8, production sampler.

## Step 0 manifest and ledger
- results/manifest.json: step-1 input cap_c24.pt sha256 7b67f43b36f0..., 4 cal76 prompts (DeepScaleR-Preview derived, deduped vs MATH train+test/MATH-500/AIME24/25), T=2099 decode steps, 24 GDN layers; existing tables (E-0179 cost2/cost3 from the 12 split178 traces, calib152 Eq. 8 table = WikiText-2) with shas. Zebra cap_a.pt (E-0180 replay) excluded. Captures t{k}_L{j}.pt of split178 no longer exist; only their derived tables are used.
- Ledger: engine bytes_per_seq (ledger170.py) = 6,997,760 B for HX1017 (DM0 and DM1) and for every plan A,B,C,D,AB,S1,S2 (DM1). Quad adds a 4 B x 24 layer row counter (d170.py, scheduler bookkeeping) = 96 B -> deployed quad budget 6,997,856 B = lib157.by(HX1017) = all plans. 6,998,368 is the DP cap REF (DB7's ledger), 512 B above HX1017; 608 = 512 + 96. Fixed deployed budget: 6,997,856 B.

## Step 1 (rep182.py, GPU-h ~0.1; 4 rows x T=2048, 16 reads, 768 heads x {2q,3,4,6,8,2n})
- Replay reproduces E-0180 dith180 state error exactly (ratio 1.0, nearest and quad); propagation identity (sum of propagated codec + queue residuals == replayed readout error) holds to 3e-12 median.
- Scale-normalised writeback residual r (median over heads): 2-bit quad var 0.32, clip 7.3 %, lag1/2/8/32 autocorr -0.02/-0.24/+0.17/-0.20 (structured, not white: quadratic phase leaves lag structure); 2-bit nearest var 0.056, clip 4.7 %, lag1 +0.06, sum of lags 1-32 = +0.55 (coherent) vs quad -0.28; widths >=3 (quad == nearest) |rho| <= 0.03. Means ~0 for all.
- Readout error (q-read, unprojected) by width: 2q 1.6e-3, 2n 3.7e-3, 3 3.8e-4, 4 2.7e-4, 6 4.4e-5, 8 1.0e-5. Quad 2-bit is 2.3x lower than nearest.
- G_signed / G_diag median ratio: 2q 0.87, 2n 2.14, 3 1.38, 4 1.20, 6 1.09, 8 1.04: cross-time terms are positive (coherent) for nearest and widths 3-4 and slightly negative for quad 2-bit, so the independence approximation under-states nearest 2-bit by 2x and over-states quad 2-bit.
- Rank agreement over 4608 head-widths: G_signed vs replay readout rho 0.968, G_diag 0.954 (within-head width order agreement 0.92 / 0.89); G_diag vs G_signed 0.985. G vs existing E-0179 flat projected table 0.87, vs C5 0.87, vs C2 0.71.
- On the 16 E-0172 plans (nearest-codec exit): G_diag 19-20/63, G_signed 20-21/63 resolved pairs (anti-ordered, rho -0.3), the unprojected own readout error likewise (20/63) vs E-0179 flat (projected through gn and W_o) 38/63, C2 49/63. => the q-read G misses the gn/W_o projection that the other tables contain.

## Step 2 plans and frozen forecasts
6 plans: HX1017, A=flat-favoured swap (half 0), B=flat-favoured (half 1), C=C2q-favoured (half 0), D=Gsigned-favoured (half 1), AB=A+B (disjoint). A swap = 100 disjoint head pairs EXCHANGING widths (width histogram and bytes identical 421/163/98/68/18; 200 heads moved, 400 for AB). Chosen to maximise cost-vs-cost sign disagreement.
- forecasts.json sha256 ff3712f028aeef1161371be0be4d5f09251e52ade8e63cc7afe762fb097ca807 (frozen before any generation; BLIND, primary). Costs: C2n, C2q, C5 (nearest-priced), flat (nearest), Eq8, Gdiag, Gsigned (quad-priced). Same predicted order for exit and structure.
- forecasts2.json sha256 3f7f5169a89f0ea531d19337af27764a9581086bcbbb91ed6a32ed8c15c83869 (F2: quad-priced C5q, flatq, escalation swaps S1,S2; F3: forward required-vs-decoy key log-odds). NON-BLIND for A-D: it was frozen after the executor had read rates and paired CIs of HX1017, A, B, C, D (session interruption); blind only for AB (AB outcome unread until frozen). Its content is computed from tables / forward replay, not from outcomes (only HX1017 generated prefixes are used for F3), but treat it as post hoc for A-D.

## Step 3 truth (6 arms x 200 items; ~1.75 GPU-h, GPU 1; items_a.json sha 55a6bcef...; raw rows results/truth_out/)
| arm | exit miss all | math (160) | struct (40) | struct loss | mean tokens | vs HX1017 exit_all [95 % CI], discordant (arm-only/HX-only) |
|---|---|---|---|---|---|---|
| HX1017 | 62.0 % | 76.3 | 5.0 | 5.0 (0 given exit) | 12,326 | |
| A | 71.5 | 85.6 | 15.0 | 17.5 | 13,487 | +9.5 [+4.5,+14.5] 25/6 resolved |
| B | 71.0 | 83.8 | 20.0 | 20.0 | 13,240 | +9.0 [+4.0,+14.0] 22/4 resolved |
| C | 65.5 | 79.4 | 10.0 | 10.0 | 12,520 | +3.5 [-0.5,+7.5] 13/6 unresolved |
| D | 77.0 | 90.0 | 25.0 | 25.0 | 14,045 | +15.0 [+9.5,+20.5] 33/3 resolved |
| AB | 77.5 | 90.0 | 27.5 | 32.5 | 14,226 | +15.5 [+10.0,+21.0] 34/3 resolved |
Structure (40 prompts) vs HX1017: A +12.5 [0,+25] 6/1 unresolved; B +15.0 [+5,+27.5] 6/0 resolved; C +5.0 [0,+12.5] 2/0 unresolved; D +20.0 [+10,+32.5] 8/0 resolved; AB +27.5 [+12.5,+42.5] 12/1 resolved. Length: A +1161 [633,1702], B +914, C +194 [-224,612], D +1719, AB +1900 tokens (all except C resolved).
Key reading: every one of the five swaps is worse than HX1017 (HX1017 is a local optimum for random exchanges); structure loss is almost entirely missing-exit (after a closed </think> only A lost 1 required-key answer and AB 2; HX1017, B, C, D 0), so on these prompts the structure outcome is NOT independent of the exit outcome; no instruction-retention failure (B2-type) was reproduced.

## Scoring per cost (resolved pairs among 15 arm pairs, CI excludes 0; exit: 12 resolved, structure: 5 resolved; swap-vs-swap = pairs not involving HX1017)
| cost | exit correct | (of which swap-vs-swap /8) | structure correct (/5) | AB sign reversed? | qualifies (frozen conflict rule) |
|---|---|---|---|---|---|
| C2n (nearest-priced) | 10/12 | 7 | 5 | no | yes |
| C2q (quad-priced) | 10/12 | 6 | 5 | no | yes |
| Eq8 (published) | 10/12 | 6 | 5 | no | yes (ties best; predicts "all swaps worse" so HX pairs are free) |
| Gsigned | 8/12 | 5 | 3 | no | no |
| Gdiag | 7/12 | 4 | 3 | no | no |
| C5 (label-grad, nearest) | 2/12 | 2 | 0 | yes (exit, structure) | no |
| flat (nearest) | 2/12 | 2 | 0 | yes | no |
| forecasts2 (non-blind A-D): C5q | 2/12 | 2 | 0 | yes | no |
| forecasts2: flatq | 3/12 | 3 | 1 | yes | no |
| forecasts2: F3 forward key log-odds (structure-specific, not a rival in the rule) | 11/12 | 7 | 5 | no | n/a |
Reading: C5 and flat (and their quad-priced versions, so codec pricing is NOT the explanation) predicted A, B, AB and D as better than HX1017 and are reversed (A,B,D,AB all measured worse; AB reversed). Gdiag/Gsigned got the sign of A,B,AB right but ranked D (their own favoured swap, predicted best) as the worst arm (A-D, B-D, C-D wrong), and signed was slightly better than diag (8 vs 7 of 12, 3 vs 3 of 5; difference 1 pair, not distinguishable). C2 (both pricings), Eq8 won; Eq8's score is largely from predicting every swap worse (HX1017 is optimal); against swap-only pairs C2n 7/8 vs Eq8/C2q 6/8, a 1-pair gap. Eight swap-vs-swap pairs, one seed: no ranking among C2n, C2q, Eq8 is supported.
The F3 forward key-vs-decoy margin (HX1017 38 prefixes, 20.3 nats, saturated: required-token prob ~1) shifted -0.39 A, -1.13 B, +0.09 C, -0.47 D, -1.66 AB, -1.39 S1, -0.67 S2 nats; ordered 11/12 exit and 5/5 structure resolved pairs (misses B-D). Non-blind caveat above; its signal is the same ordering as the exit outcome, so it does not isolate retention.

## Additivity (AB vs A+B vs HX1017, item-paired bootstrap 4000)
exit_all dAB +15.5 vs dA+dB +18.5: AB - (A+B) = -3.0 pp [-9.5,+3.5] (not non-additive; mild sub-additivity); math -3.1 [-10.6,+4.4]; struct exit -2.5 [-15,+10]; structure 0.0 [-15,+15]; length -175 tokens [-871,+513]. No resolved non-additivity, but CIs (+-6.5 pp) cannot exclude +-6 pp interaction. All costs are additive by construction and none predicted the sign wrongly on AB except C5/flat/C5q/flatq (reversed).

## Verdict for the conflict rule
Qualify for a next DP test: C2n, C2q, Eq8 (exit 10/12 and structure 5/5, not reversed on AB); not G (diag or signed), not C5/flat in either pricing. G is therefore not competitive in this test: it orders swap-vs-swap exits 4-5/8 against 6-7/8 for C2/Eq8, and fails for its own favoured plan D. Caveats: (a) the panel is dominated by a single fact (HX1017 beats every random exchange), so HX-pair scores are cheap; (b) E-0179's C2 failed in DP (C2DP -17 pp) while passing this local test: local exchange ordering does not certify a DP allocation; (c) structure loss here tracks missing exit, so required-structure retention is untested; (d) G uses the unprojected q-read and was anti-ordered on the 16-plan exit gate already (step 1), consistent with this result; (e) one seed, 200 items; (f) the S1/S2 escalation arm was cancelled by the coordinator.

## Deviations and GPU-h
- Step 1 used cap_c24.pt (T=2048, 4 prompts) not 4 traces x T=512 (split178 captures no longer exist); 16 reads/row.
- Plan swaps were K=100 pairs of width exchanges (byte-neutral by construction), not DP re-solves.
- Partial outcome read before F2/F3 freeze (see Step 2). forecasts2 add-ons S1,S2 were frozen but never scored.
- Escalation (+200 fresh items, items_b.json sha in truth/) was started on GPUs 1 and 6 (HX1017_b and S2_b complete, S1_b and C_b partial) and then stopped by the coordinator by exact pids; those rows are NOT scored and not used.
- GPU-h: step 1 + smoke 0.1, ledgers ~0.15, truth-a 6 arms ~1.75, F3 probe 8 plans ~0.8, escalation (cancelled, unused) ~1.1; total ~3.9 of 14.
- Code: experiments/E-0182/code (rep182.py, ana_s1_182.py, mkplans182.py, mkswaps182.py, mkprompts182.py, truth182.sh, run182f.py, mkf3_182.py, score182.py); results: results/{manifest.json,s1_summary.json,s1_tables.npz,plans/,truth_a_primary.json,truth_a_with_forecasts2.json,ledger/,truth_out/}.
