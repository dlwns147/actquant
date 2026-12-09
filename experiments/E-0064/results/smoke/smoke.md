# exec_5 update (2026-12-09), CURRENT: code hash **8da834d2da42268f7437364e17e58f90699c67f8c08efd4849ff091869c2feb4**
Fix round for launch_4.md (4 scorer issues). scorer.py changes: (1) the sign may be followed directly by a currency symbol ("-$18", "-\$18" are -18; "10 - 5" and "- 5 apples" stay positive); (2) every numeric token keeps its position: a zero-denominator fraction or a scientific token with |exponent| > 10000 has value None, is the final token when last, and makes the item wrong_number (no fallback to an earlier number); (3) equality is exact Fraction equality (18.0000001 vs 18 is now wrong; the 1e-6 tolerance is gone); (4) no float anywhere (1e400 vs 18 -> wrong_number, no exception).
Tests (all on this hash): tests_numbers_exec5.log 78 cases ALL_PASS (new: -$18 vs -18 True / vs 18 False, -\$18, $-18, +$18, \boxed{-\$18}; "Estimate 18. Final answer: 1/0" vs 18 False; 18 then \frac{1}{0} False; 1/0 then 18 True; 18 or 1e999999999 False; 1e400 vs 18 False, 18 vs 1e400 False, 1e400 vs 1e400 True; 18.0000000000000001 vs 18 False; 0.30000000000000004 vs 0.3 False; 1/3 vs \frac{2}{6} True; and the old "18.0000001 vs 18" expectation flipped to False); tests_scorer_exec5.log ALL_PASS (+4 token-level cases: neg_currency, undefined_final_after_18, near_18_not_equal, huge_1e400, all wrong_number, no exception); tests_other_exec5.log (aggregate, sampler) ALL_PASS.
Parser branches on real completions (code/branch_count.py -> results/smoke/branch_count_exec5.json; scored span = text after the first </think>; 115 completions with </think>: E-0063 dev 82 of 240 rows (6 arms x 40), E-0064 smoke 4 of 24, E-0064 dev re-check 29 of 80; 2,955 numeric tokens):
| branch | final (scored) token | anywhere in span |
|---|---|---|
| currency | 6 | 588 |
| sign (explicit -/+) | 1 | 11 |
| percent | 3 | 35 |
| LaTeX \frac | 1 | 38 |
| fraction a/b | 0 | 4 |
| leading point | 0 | 0 |
| scientific | 0 | 0 |
| undefined (zero denominator / huge exponent) | 0 | 0 |
Old (exec_4, code/scorer_exec4.py) vs new scorer: **0 disagreements** in answer string or credit on all 115 completions. Currency+sign (the launch_4 case) did not occur in any final token. Per source: E-0063 dev final currency 5, percent 1, latex 1, sign 1; E-0064 dev final currency 1, percent 2; smoke none (per_source in the json). Caveat: only completions that closed </think> are scored; the rest are cap_* and have no parsed answer.
Rescore (no generation; results/smoke/rescore_exec5.json, results/dev_recheck/rescore_exec5.json): smoke 12 files unchanged (4B rtn8 0, weyl8 1, ef8 1, ef62 1, pace48 1, fp 0; 2B all 0); dev re-check 4B rtn8 6 -> 6, ef8 23 -> 23, 0 changed rows. Dev gate (dev_check.py): ef8 0.575 - rtn8 0.15 = **+0.425** [0.25, 0.60], only-ef8 19, only-rtn8 2, threshold 0.10: **pass**. score.py on the smoke (aggregate rerun): problems [], verdict hold, lock_ok true (score.out). Known-answer contrast unchanged (synthetic rows; aggregate / score code unchanged).
Note: rescore.py writes the pre-rescore rows to <name>.exec3.jsonl, so results/dev_recheck/*.exec3.jsonl now hold the exec_4 rows (the exec_3 rows are gone); *.exec2.jsonl still hold exec_2's.

Code hash (exec_4, `find code -type f | sort | xargs sha256sum | sha256sum`): **026b2872a030333766fca719d44f8d67b4a69add0fc788ee830f71e640ed706c**.
exec_4 fix for launch_3.md ("My answer is .18" read as 18): scorer.py now has ONE number tokenizer (`numbers`, `last_number`, `equals_gold`): sign (not glued to a preceding word/digit), thousands commas, leading-point (.18 -> 0.18) and trailing-point (18. -> 18) decimals, a/b, LaTeX \frac/\dfrac/\tfrac, scientific (1.8e1, 1.8 \times 10^{1}), percent / currency / units skipped; credit = numeric equality with gold, tolerance 1e-6 (a zero denominator is dropped). Tests: results/smoke/tests_numbers_exec4.log (53 table-driven cases incl. every launch_1/2/3 number case, ALL_PASS), tests_scorer_exec4.log (18 token-level cases incl. .18 -> wrong_number, "18." -> correct, ALL_PASS), tests_other_exec4.log (aggregate + sampler ALL_PASS).
Rescore of saved completions (no generation; results/smoke/rescore_exec4.json, results/dev_recheck/rescore_exec4.json): smoke 12 files unchanged (4B rtn8 0, weyl8 1, ef8 1, ef62 1, pace48 1, fp 0; 2B all 0). Dev re-check 4B: rtn8 6 -> 6; ef8 20 (exec_2) -> 22 (exec_3) -> **23** (exec_4; the one new credit is idx 1319 "25.00" vs gold 25, now numerically equal). Dev gate re-applied: ef8 0.575 - rtn8 0.15 = **+0.425** [0.25, 0.60], only-ef8 19, only-rtn8 2, cap rate rtn8 0.85 / ef8 0.425, threshold 0.10: **pass**. score.py on the smoke (rerun after aggregate.py): problems [], verdict hold, lock_ok true (score.out). Known-answer contrast unchanged (synthetic rows; aggregate / score code unchanged).
Everything below describes earlier hashes; its numbers stand with the rescored values above.

# exec_3 update (2026-12-09), CURRENT: code hash **e572ac0eb1734a741ebef4525a46dd283d66e4c8efb3f691c360c87a1065a143**
Fix for launch_2.md issue 1: scorer parses the last number after </think> (no boxed priority). Tests in both directions (tests_scorer_exec3.log, ALL_PASS): boxed 17 then "the final answer is 18" (gold 18) -> correct; boxed 18 then "which is half of 36" -> wrong_number (answer 36, registered convention). test_aggregate and test_sampler ALL_PASS (tests_other_exec3.log).
Rescore of saved completions (no generation; rescore_exec3.json): smoke 12 files unchanged; dev re-check rtn8 6 -> 6, ef8 20 -> 22 (idx 434 and 5629 "\\%" answers now read as 80 / 50). Dev gate: +0.40 [0.225, 0.575] >= 0.10 pass. score.py on the smoke: problems [], verdict hold (score.out). Known-answer contrast: unchanged (synthetic rows, aggregate/score code unchanged).
Everything below this section describes exec_2's hash 62a241b0…; its test outputs and smoke3 raw outputs stand with the rescored numbers above.

# E-0064 smoke — exec_2 fix round (2026-12-09), CURRENT

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`, in experiments/E-0064):
**62a241b0a44702d6089eb8e79801cc1aac9bb6ae290a28b838c91c0ce389c35d**. The tests, smoke3 (E-0064-smoke3-*, 12 jobs), the dev
re-check (E-0064-devcheck2-4B-{rtn8,ef8}), the known-answer contrast and score.py all ran on this hash. No code changed afterwards.
sanity.py / ids_check.py / arms.py / items.py are unchanged since exec_1, so the sanity, H phase-identity and 300-id rows of the
exec_1 table below still hold.

## Fixes (launch_1.md issues 1-5) and their tests (tests.log: scorer, aggregate and sampler all ALL_PASS)
| # | fix | test | expected | actual | tol | pass |
|---|---|---|---|---|---|---|
| 1 | generate stops on EOS 248046 only; scorer: pad 248044 is not a stop; EOS credited only at index <= cap-2 | test_scorer pad_only_no_stop / pad_then_eos / stop_at_last_slot (EOS idx 63, cap 64) / stop_one_before_last_slot (idx 62) | cap_after_think / correct / cap_after_think / correct | same | exact | yes |
| 2 | point gates from integer counts | gap exactly 0.10 (EF 90, RTN 60 shared, Weyl = EF, n 300) | WIN, R = 1 (float 0.3-0.2 = 0.09999999999999998 fails) | WIN, R 1.000 [1.0, 1.0] | exact | yes |
| 2 | | gap 29/300 | INCONCLUSIVE | INCONCLUSIVE | exact | yes |
| 2 | | R exactly 0.8 with cap gap exactly 15/300 = 0.05; cap gap 16/300 | WIN; HOLD | WIN [0.72, 0.875]; HOLD | exact | yes |
| 2 | | R 0.79; R exactly 0.3; R 0.31 | HOLD; KILL; HOLD | same | exact | yes |
| 3 | R interval keeps negative-denominator ratios; zero-denominator draws = -inf (lower) / +inf (upper) | _ci_R on 9000 x 0.8, 700 x (-2), 300 x 0.5 | lower = np.percentile of all ratios = -2.0 (old filter: 0.5) | [-2.0, 0.8] | exact | yes |
| 3 | | 2% / 3% zero denominators | [0.8, 0.8] / [-inf, inf] | same | exact | yes |
| 4 | sampler = HF's own warpers (TopK 20 keeps ties, TopP 0.95, MinP 0) + 1 uniform/step inverse CDF, per-item seed 64000 + id | test_sampler.py (sampler_test.json): reference = GenerationMixin._get_logits_processor for E-0063's call | kept set equal, max abs prob diff 0 on 3 tie vectors | 0.0, 0.0, 0.0 (kept 20/5/19); exec_1 sampler differed by 0.018 / 3e-8 / 0.016 (kept 18/5/17) | exact | yes |
| 4 | | 400,000 inverse-CDF draws vs p; vs torch.multinomial | max z < 5; chi2 < 43.0 (df 19); 0 zero-prob draws | z 1.65; chi2 13.3; 0 | stated | yes |
| 4 | | item draws alone vs in batches of 3, any order | identical | identical | exact | yes |
| 5 | aggregate --full validates every model x arm (12) = exactly one test row per draw id, else exit 2 writing nothing | complete; 4B/weyl8 one id missing; 2B/fp file missing; 4B/rtn8 one train row (mixed split); 4B/ef8 duplicate | rc 0 + files; rc 2, nothing written (x4) | same | exact | yes |
| 5 | | test rows without --full | rc 2, nothing written | same | exact | yes |

## Production smoke (smoke3): 2 GSM8K-TRAIN dev items (51, 156) x 6 arms x 2 models, bs 2, cap 4096, GPUs 2 / 5 / 7, all 12 rc 0
| model | arm | correct | ftypes | tokens (51 / 156) | first token differing from fp (51 / 156) | max kept / steps kept > 20 |
|---|---|---|---|---|---|---|
| 4B | fp | 0 | 2 cap_open_think | 4096 / 4096 | — | 19 / 0 |
| 4B | rtn8 | 0 | 2 cap_open_think | 4096 / 4096 | 34 / 59 | 19 / 0 |
| 4B | weyl8 | 1 | correct (51), cap_open_think | 1921 / 4096 | 34 / 42 | 18 / 0 |
| 4B | ef8 | 1 | correct (51), cap_open_think | 1445 / 4096 | 34 / 42 | 19 / 0 |
| 4B | ef62 | 1 | correct (51), cap_open_think | 2164 / 4096 | 34 / 25 | 18 / 0 |
| 4B | pace48 | 1 | correct (51), cap_open_think | 1704 / 4096 | 34 / 42 | 18 / 0 |
| 2B | all six | 0 | cap_open_think | 4096 | rtn8 37/38, weyl8 75/67, ef8 101/52, ef62 37/46, pace48 37/39 | 19-21; 2B weyl8: 2 steps with 21 kept (a real tie at the 20th logit) |
Every stop is EOS 248046; no pad token was emitted in any body; no EOS fell in the cap slot. Measured bits/value as before
(rtn8 / weyl8 / ef62 8.375, ef8 24.375; pace48 formula 6.4375 on 4B, 6.6875 on 2B). Peak 8.3 GiB (4B, bs 2), 3.7 GiB (2B).

score.py (`python scripts/score.py experiments/E-0064 --results results/smoke` -> score.json): verdict hold, **problems []**,
lock_ok true; win row verdict_win_flag/all 0.0 (not met, n 2), kill row verdict_kill_flag/all 0.0 (not met, n 2); by model 4B
0.0 (n 2), 2B no rows. aggregate on the smoke: 4B counts rtn8 0, weyl8 1, ef8 1 -> R 1.0, interval (-inf, inf) (2,473 of
10,000 resamples have a zero denominator), INCONCLUSIVE (gap lower 0.0).

## Known-answer contrast (known_answer.py -> aggregate.py -> score.py; known_answer/{win,kill}), current code
Synthetic 300 units: rtn8 0-89, ef8 0-179, ef62 = rtn8, pace48 = ef8.
- weyl8 0-173: registered R = (174 - 90) / (180 - 90) = **+0.9333** expected; computed 0.9333 [0.876, 0.978], 0 zero-denominator
  draws, WIN; weyl8 - ef62 +0.28, weyl8 - pace48 -0.02; score.py **promote** (win 1.0 met, kill 0.0), problems [].
- weyl8 0-94: expected R = 5 / 90 = 0.0556; computed 0.0556 [0.012, 0.109], KILL; score.py **kill**, problems [].

## Dev re-check, prereg (v), corrected scorer + sampler (dev_recheck/dev_check.json; GPUs 7 / 5, bs 40)
40 E-0063 dev items (train), 4B: rtn8 **6 / 40** (cap 0.85; 34 cap_open_think), ef8 **20 / 40** (cap 0.425; 17 cap_open_think,
3 wrong_number). ef8 - rtn8 = **+0.35** [0.175, 0.525] (only-ef8 16, only-rtn8 2). Start condition >= 0.10: **pass**.
Wall 546 s (rtn8) / 622 s (ef8), co-tenant with smoke3; peak 15.5 / 16.5 GiB. Max kept candidates 20 (rtn8) / 19 (ef8), 0
steps with > 20; 0 pad tokens in bodies; 0 EOS in the cap slot.

---

# SUPERSEDED: exec_1 record (hash c73ac9c9…; sampler / scorer / aggregate since fixed). Raw files of smoke2 and the exec_1
# dev re-check were overwritten by smoke3 / devcheck2 (same paths).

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
