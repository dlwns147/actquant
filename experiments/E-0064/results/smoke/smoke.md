# E-0064 smoke (exec_1, 2026-12-09)

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`, in experiments/E-0064):
**c73ac9c99f241c45f2af50b28850f22df3248c216de40e590c67dce3900a36d9**. The smoke2 jobs, the dev re-check, the tests and the
known-answer contrast all ran on this hash. sanity.py and ids_check.py ran earlier, on hash f652d3bd28020e2c. The files they
use (arms.py, items.py, sanity.py, ids_check.py) have not changed since. The first smoke (E-0064-smoke-*, hash
f652d3bd) ran the T 0.6 sampler of prereg rev 1. It is superseded and its outputs were deleted; its logs stay in results/logs.

## Sanity (results/smoke/sanity.json, ids_check.json; GPU 2)
| check | expected | actual | tolerance | pass |
|---|---|---|---|---|
| S1 rtn8 == hybridquant fake_quant int8 g128 | identical | identical | exact | yes |
| S2 pack/unpack round trip, rtn8 / weyl8 / ef8 / ef62, H = 32 (4B) and 16 (2B) | exact; 8.375 / 8.375 / 24.375 / 8.375 b | exact; 8.375 / 8.375 / 24.375 / 8.375 | exact | yes |
| K known answer (sub-step erasure, 200 stores of +0.1 step) | RTN error 20 steps; Weyl ≤ 1.5 | RTN 20.000; Weyl 1.228; diff +18.77 | RTN ±1 | yes |
| H counter-hash phase == E-0063 table phase, item train:51, prefill + 64 greedy steps | identical codes at every store | 4B: 1560 stores x 24 layers identical, logits diff 0; 2B: 1170 stores x 18 layers identical, diff 0; 0 persistent phase tensors | exact | yes |
| S3 fp hook == no hook (4B logits, 17 positions) | 0 | 0.0 | exact | yes |
| S3 rtn8 == hybridquant quantized_cache(state int8) | 0 | 0.0 | exact | yes |
| state dtype at the store point (fp arm = FP32 reference) | float32 | torch.float32 [1, 32, 128, 128] | — | yes |
| loader: GSM8K test[0] | "Janet’s ducks lay 16 eggs per day", gold 18, 1319 items | same | exact | yes |
| 300-id check | 300 unique, = re-draw (seed 63063, pool 1119), 0 overlap with E-0054 subset / rows and E-0061 rows | all as expected | exact | yes |
| scorer constructed cases (test_scorer.py, 9 cases incl. stop at the last slot / one past the cap) | typed as listed | all 9 match | exact | yes |
| aggregate constructed outcomes (test_aggregate.py: WIN, WIN with pace above, KILL, HOLD x2, INCONCLUSIVE, cap rule → HOLD, phase identity fail → INCONCLUSIVE) | as listed | all 8 match | exact | yes |

## Production smoke (smoke2): 2 GSM8K-TRAIN dev items (51, 156) x 6 arms x 2 models, bs 2, cap 4096
12 jobs (E-0064-smoke2-*), GPUs 2 / 5 / 7, 4 jobs per GPU, all rc 0. Per arm and model: raw/<model>_<arm>.jsonl (token ids
through the stop event), .info.json and .traces.npz (per-step margin / entropy). The packed round trip (store 64, all
GDN layers) was ok in all 8 packed-arm runs. Measured bits/value: rtn8 / weyl8 / ef62 8.375, ef8 24.375. The pace48
formula gives 6.4375 on 4B and **6.6875 on 2B**, because the 2B calibration selects a different share of high heads.

| model | arm | correct | ftypes | tokens (51 / 156) | first token differing from fp (51 / 156) |
|---|---|---|---|---|---|
| 4B | fp | 1 | correct, cap_open_think | 1448 / 4096 | — |
| 4B | rtn8 | 0 | 2 cap_open_think | 4096 / 4096 | 38 / 26 |
| 4B | weyl8 | 0 | 2 cap_open_think | 4096 / 4096 | 46 / 142 |
| 4B | ef8 | 1 | correct, cap_open_think | 3169 / 4096 | 98 / 195 |
| 4B | ef62 | 0 | 2 cap_open_think | 4096 / 4096 | 16 / 26 |
| 4B | pace48 | 0 | 2 cap_open_think | 4096 / 4096 | 0 / 26 |
| 2B | all six | 0 | cap_open_think (pace48 item: 1 +loop) | 4096 | rtn8 36/50, weyl8 25/45, ef8 85/50, ef62 25/8, pace48 0/32 |

The arms share fp's sampled tokens up to the first differing logit, so the per-item seed pairs them. pace48 differs at
token 0 on item 51 because its int8 k/v buffer also acts in the prefill.

score.py (`python scripts/score.py experiments/E-0064 --results results/smoke`, results/smoke/score.json): verdict
hold, **problems []**, lock_ok true. Win row verdict_win_flag/all = 0.0 (not met, n 2), kill row verdict_kill_flag/all = 0.0
(not met, n 2), by model: 4B 0.0 (n 2), 2B no rows (flags carry the 4B decision only). Notes: "all 2 units have the same
value". This is by design, since the flags are per-level constants as in E-0055. aggregate.py on the smoke: 4B INCONCLUSIVE (gap
0.5 [0, 1], R 0.0, interval (−inf, inf): 2,473 of 10,000 resamples undefined), 2B INCONCLUSIVE.

## Known-answer contrast (code/known_answer.py → aggregate.py → score.py; results/smoke/known_answer/{win,kill})
Synthetic 300 units (split "synthetic", not model outputs): rtn8 correct on units 0-89 (0.30), ef8 on units 0-179 (0.60), ef62 = rtn8,
pace48 = ef8; capped = not correct.
- weyl8 on units 0-173 (0.58): registered R = (0.58 − 0.30) / (0.60 − 0.30) = **+0.9333** expected; computed 0.9333 [0.876, 0.978],
  WIN, weyl8 − ef62 +0.28, weyl8 − pace48 −0.02; score.py **promote** (win 1.0 met, kill 0.0 not met), problems [].
- weyl8 on units 0-94 (0.3167): expected R = 0.0556; computed 0.0556 [0.012, 0.109], KILL; score.py **kill**, problems [].

## Dev re-check, prereg (v) (results/dev_recheck/dev_check.json; E-0064-devcheck-4B-{rtn8,ef8}, GPUs 2 / 5, bs 40)
40 E-0063 dev items (train), 4B, registered sampler (T 1.0, top-p 0.95, top-k 20, seed 64000 + id) and token-level
scorer: rtn8 5 / 40 (0.125, cap 0.85), ef8 19 / 40 (0.475, cap 0.475). ef8 − rtn8 = **+0.35** [0.175, 0.50] (only-ef8 15,
only-rtn8 1). Start condition ≥ 0.10: **pass**. Wall 529 s (rtn8) / 585 s (ef8) per 4096-step batch of 40. The 4 smoke2 jobs shared each GPU for the first ~4-5 min.
Peak 15.4 / 16.4 GiB.
