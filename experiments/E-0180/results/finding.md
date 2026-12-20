# E-0180 finding: subtraction alone is NOT enough; the subtractive golden-ratio (Weyl) dither is catastrophic

Frozen prediction (weylsd below quad on MATH by >= 10 pp, at or below nearest, more caps): the first and third parts hold (by a far larger margin than predicted: -71.5 pp), the second holds (-58 pp vs nearest). The direction is right; the size is not "a drift that costs ~10 pp" but a collapse of the codec (replay error 1e12).

## What was built
Arm weylsd = E170_DM 7: DM 5 phase (u_weyl, alpha = phi - 1) and DM 5 encoder expression verbatim (z = 2 floor((y+3)/2 + u) - 3, the `DM >= 5` branch is untouched); only the reconstruction changes to quad's subtractive decode x = s clamp(z - 2d, -3, 3), d = u - 1/2 at the previous write's phase (kernel `_dec`, torch `dec_mode`/`enc_mode`, HF prefill path `fit_dither`). Code: experiments/E-0180/code/patch180.py (+ dithlib170/d170 edits), eqidx180.py, dith180.py, mkqueue180.py, analysis180.py.

## Checks (gs15 GPU 0; results/qual)
- Encoded-index equality DM 7 vs DM 5 on identical inputs (kernel gdn126s.step, E-0159 capture, layers 0,5,11,17,23, step 0 and slot-change step, 7,139,200 values): 0 unequal in codes, aux, queue arrays and o (eqidx.json). Replay: 0 of 1.41e10 stored levels unequal between enc_mode(7) and enc_mode(5) on the same U, s, u.
- Phase function Triton vs torch, DM 1,2,5,6,7: 0 unequal in 35 cases of 16,384.
- Kernel stage check DM 7 (layers 0,11,23, 300 steps, 4 rows, slot change, 1.02 G values): enc_stage_differ 0; dec path 0 (kt_dm7.json). Engine test (8 Zebra items, chunk path, rollovers): stage differ 0; join (HF decoded prompt-end state vs torch decode with kernel phase TT-1): 0 of 64,356,352 differ, 192 layer-joins.
- DM 5 engine hash unchanged vs E-0175 (8a23a27e...), switch-off sha c8bd92c0..., ledger 6,997,760 B for DM 0/5/7 (identical; E-0175's own ledger file gives the same 6,997,760).
- Preflight 1 item per task through queue_score170.sh: MATH item finished at 16,313 tokens (scored 0, text degenerates into loops), Zebra item capped.

## Forced replay (HX1017 plan, T=512, 24 layers, width-2 heads, 4 traces each; relative squared state error at t = 63/127/255/511)
| capture | arm | 63 | 127 | 255 | 511 |
|---|---|---|---|---|---|
| ZebraLogic | rtn | .339 | .446 | .539 | .594 |
| | quad | .343 | .397 | .424 | .432 |
| | weyl | .942 | 1.375 | 1.723 | 1.760 |
| | weylsd | 2.88 | 9.38 | 7.8e3 | 1.3e12 |
| DeepScaleR | rtn | .324 | .453 | .523 | .640 |
| | quad | .345 | .410 | .418 | .445 |
| | weyl | .859 | 1.328 | 1.591 | 1.806 |
| | weylsd | 2.25 | 15.8 | 1.6e5 | 2.6e14 |
rtn/quad/weyl reproduce E-0175's replay exactly. weylsd grows geometrically (matches E-0170's divergent subtractive linear-phase row; the phase-drift reading predicted growth). Published (non-subtractive) Weyl is bounded but ~4x rtn.

## PoC (seed 162001, cap 16,384, HX1017, same engine copy and GPU for all arms; acc counts capped as wrong)
MATH 200 (E-0178 PoC set) | acc | cap | finished acc (n)
- weylsd 9.0 | 78.0 | 40.9 (44)
- weyl, E-0175 rows (same items, seed) 68.5 | 26.5 | 93.2 (147);  weyl rerun here 67.5 | 30.0 | 96.4 (140)
- quad, E-0178 HX1017 rows 80.5 | 15.5 | 95.3 (169);  quad rerun here 80.5 | 15.5 | 95.3 (169)
- quad, E-0173 rows 76.5 | 18.0; nearest, E-0173 rows 65.0 | 32.5; nearest rerun here 67.0 | 30.0 | 95.7 (140)

ZebraLogic 150 (seed-0 draw random.Random(0).sample of the 546 manifest) | acc | cap | finished acc (n) | "solution" retained among finished | among all
- weylsd 1.3 | 78.0 | 6.1 (33) | 36.4% (12 of 33; 21 finished without it) | 8.0%
- weyl E-0175 74.7 | 22.0 | 95.7 (117) | 95.7% | 78.0%;  weyl rerun 78.7 | 18.7 | 96.7 (122) | 96.7% | 80.0%
- quad E-0173 81.3 | 16.7 | 97.6 (125) | 97.6% | 82.0%;  quad rerun 81.3 | 16.7 | 97.6 (125) | 98.4% | 84.0%
- nearest E-0173 74.0 | 24.0 | 97.4 (114) | 97.4%;  nearest rerun 74.7 | 24.0 | 98.3 (114) | 98.3%

Paired differences in pp (item bootstrap, 4,000 resamples, seed 180, 95% percentile CI); cap-share difference in brackets
| contrast | MATH | Zebra |
|---|---|---|
| weylsd - weyl (E-0175 rows, primary) | -59.5 [-66.5, -52.0] (cap +51.5 [+43.5, +59.5]) | -73.3 [-80.0, -66.0] (cap +56.0 [+48.0, +64.0]) |
| weylsd - quad (MATH: E-0178 rows; Zebra: E-0173 rows) | -71.5 [-78.0, -65.5] (cap +62.5) | -80.0 [-86.7, -72.7] (cap +61.3) |
| weylsd - nearest (E-0173 rows) | -56.0 [-62.5, -49.0] | -72.7 [-79.3, -65.3] |
| weylsd - weyl (rerun, same batch) | -58.5 [-65.0, -51.5] | -77.3 [-84.0, -70.7] |
| weylsd - quad (rerun) | -71.5 [-77.5, -65.0] | -80.0 [-86.0, -73.3] |
| weylsd - nearest (rerun) | -58.0 [-65.0, -51.0] | -73.3 [-80.0, -66.0] |
Context: weyl(E-0175) - quad(E-0178) MATH -12.0 [-18.5, -5.5].

## Comparability (verified, not assumed)
- quad rerun vs E-0178 HX1017 rows: 200 of 200 generated token sequences identical (same items, seed, batch 200, engine path, code): the E-0178 rows are an exact reference and the rerun reproduces them. 
- weyl / quad / nearest reruns vs E-0175 / E-0173 rows (processed in 465 / 930-item batches): token sequences differ from about token 45-70 on (batch-composition numerics) but accuracy agrees within noise (weyl 67.5 vs 68.5, nearest 67.0 vs 65.0, MATH; Zebra weyl +4.0 [-2, +10]). The E-0173/E-0175 rows are therefore comparable statistically, not bit-wise; nearest claim kept because the nearest rerun (same batch as weylsd) gives the same conclusion.
- Not mixed: E-0173 quad MATH (76.5) sits 4.0 pp below the E-0178 rows on the same items (CI [-9, +1]); both reported, conclusions identical.

## Reading (scope: one seed, MATH 200 + Zebra 150, HX1017 widths; no G-80 width claim)
Subtraction with the published linear phase does not rescue Weyl, it breaks it: MATH 9.0 vs 68.5 (non-subtractive Weyl) vs 80.5 (quad), caps 78 %, and Zebra generations lose the required "solution" object (retained in 36 % of the finished ones vs 96-98 %). The replay shows why: error grows geometrically from the first writes (2-3x rtn at t=63), consistent with a constant per-write rounding residual that integrates when the phase step is constant (linear phase), while quad's phase step changes every write. Subtraction is therefore necessary-with-the-right-phase, not sufficient; the quad phase (or an iid phase) is what makes subtractive reconstruction stable. Not tested here: a causal sign-flip/phase ablation inside the engine (alpha vs -alpha; owed per PI notebook), and whether a non-clamped or damped subtractive decode would avoid the blow-up.
