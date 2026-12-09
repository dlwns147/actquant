# E-0067 smoke (exec_1, 2026-12-09)
Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`, in experiments/E-0067): **a8d841a3607b9d5af8f980f2dd43b11aa05dd82fdea0682b0a20ae945601355b**
(analysis.py was patched once after the first smoke analysis: per-bin nanmean so items shorter than 2,048 tokens are kept; the smoke analysis and score.py were rerun on the patched code. Nothing else changed after the smoke.)

## Sanity / unit tests (code/test_codecs.py, CPU; results/smoke/tests_codecs.log) — ALL_PASS
| test | expected | actual | tolerance |
|---|---|---|---|
| Weyl phase == E-0064 StateArm._u, hash mode (t = 0, 1, 7, 64, 5000) | identical | identical | exact |
| Weyl phase == E-0064 table mode | identical | identical | exact |
| fit_codes(u=None) == statequant step_quant.fit (mixed plan 2/4/6/8/16) | identical | identical | exact (torch.equal) |
| Weyl mean code over 200 stores vs y (int heads, interior) | ~0 | max abs 0.0128 (RTN mean abs error 0.247) | < 0.05 |
| Weyl mean code vs y, 2-bit heads | ~0 | max abs 0.025 (RTN 0.545) | reported |
| pack / unpack == fake quant | equal | equal | exact |
| measured bytes == formula | 473,348 B | 473,348 B | exact |
| PW (StateQuant PureWrite, identity old-state quantizer, fp32 queue) vs exact GDN recurrence, 40 steps | 0 | state 1.5e-7, readout 1.8e-7 (rel) | < 1e-5 |
| same with the FP8 queue (shows the FP8 effect only) | > 0 | state 0.049, readout 0.066 | reported |

## GGA@44 calibration (results/gga_plan.json; E-0067-calib-gga, GPU 2, 290 s, peak 36.9 GiB)
Head counts INT2/4/6/8/FP16 = 356/154/160/66/32 (paper Table 2, 4B GGA@44: 369/139/151/77/32); integer sum 2816 (= B_int).
Bits/value (App. B.5 accounting): GGA@44 4.7467 (paper 4.753), GGA@44+PW-S8 5.7781 (paper 5.784). Measured from packed
tensors at store 64 in the smoke runs: 4.7467 b (rtn), 4.7468 b (weyl: + one int32 counter per layer and sequence in
the measured count; the formula counts one per sequence), roundtrip_ok on all 24 layers.

## Smoke through the production runner (2 dev items x 6 arms, cap 1024, bs 2; E-0067-smoke-*; all rc 0)
All 12 rows capped at 1,024 (expected: GSM8K thinking runs ~1-4K tokens). Throughput at bs 50, 384 steps (E-0067-tput-*):
fp 0.048 s/step (1037 tok/s), gga-rtn 0.167 s/step (299 tok/s), gga+pw-rtn 0.332 s/step (151 tok/s); peak 12.6 / 12.6 / 15.0 GiB.
Probe smoke (E-0067-smoke-tf2, T 300, 2 items): mean KL to fp gga-rtn 0.0149, gga-weyl 0.0106, gga+pw-rtn 0.0049,
gga+pw-weyl 0.0051, pace48 0.0043; per-head state rel. error at step 64: 0.36 / 0.45 / 0.18 / 0.23 / 0.14.
HE+ smoke (E-0067-smoke-heplus, 2 problems, gga+pw-rtn, cap 3072): 1 pass, 1 capped without code. Grader check:
163/164 canonical solutions pass (HumanEval/130's canonical times out at 20 s; excluded from rates).

## score.py on the smoke (`python scripts/score.py experiments/E-0067 --results results/smoke`)
verdict "none", problems ["no ```predictions block with rows in prereg.md"], lock_ok true, prereg sha256 a07c5775…
Expected: E-0067 is a feasibility check with no win / kill rows; per_unit.jsonl rows (acc / cap / tokens per arm and
unit, by {cap}) are written for the record.

## Known-answer contrast (code/known_answer.py -> results/smoke/known_answer, analysis.py)
Synthetic 100 items: rtn correct on 20, pw-rtn on those + 18, weyl on rtn's + 10, fp on 60.
| pair | expected diff (discordant) | computed |
|---|---|---|
| gga+pw-rtn - gga-rtn | +0.18 (18 / 0) | +0.180 (18 / 0) |
| gga-weyl - gga-rtn | +0.10 (10 / 0) | +0.100 (10 / 0) |
| fp - gga-weyl | +0.30 (30 / 0) | +0.300 (30 / 0) |
