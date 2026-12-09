# E-0072 smoke (2026-12-09, gs15 GPU 2, run id E-0072-smoke)
Code hash (find code -type f | sort | xargs sha256sum | sha256sum, inside experiments/E-0072):
892de0e0f913a7b99bb3ec27b951e7a83b8b326eabc5daf3775f6c3aebd6c948 (run72.py / arms72.py / calib.py unchanged since the
smoke job; analysis.py, errcheck.py, launch.sh, finalize.sh written while / after it ran, analysis.py run on the smoke).

## Sanity (code/sanity.py, synthetic [2,32,128,128] states; results/smoke/sanity.json) - ALL PASS
| check | expected | actual | tol |
|---|---|---|---|
| rtn6 / rtn7 == E-0064 quant | 0 diffs | 0 | 0 |
| weyl6 float64 phase vs E-0064 fp32 phi_e (code diff fraction) | < 1e-4 | 7.0e-5 | 1e-4 |
| mean abs bias after 256 stores: weyl6 < rtn6/4 | < 2.60e-3 | 5.41e-4 | - |
| bits/value rtn6 / weyl6 / rtn7 | 6.375 / 6.37506 / 7.375 | same | 1e-9 |
| bits/value rtn6a / weyl6a (codes + int32 counter for Weyl) | 6.0 / 6.00006 | same | 1e-9 |
| anchored clip on own range / 7 planted outliers | 0 / 7 | 0 / 7 | 0 |
| known-answer contrast: acc A=1 on 10 units, B=1 on 7 -> A-B | +0.30, 3/0 discordant | +0.30, 3/0 | 1e-12 |

## Production path (2 dev items 51, 156; cap 1024; bs 2): calib.py (32 x 1024 WikiText-2, 31 s) -> rtn6, weyl6a
- rtn6: both cap_open_think at 1024 (fp, pace48, gga+pw-rtn reused from E-0067 truncated at 1024: also both capped);
  coherent reasoning text, margin median 4.94 (fp 6.94). Measured 6.375 b/value, round trip exact.
- weyl6a: both stop_open_think after 209 / 111 tokens, incoherent text from the first tokens
  ("Here's a reason of something, and it has, a's the, the cut., of, ..."), margin median 0.78. 6.00006 b/value,
  round trip exact. Clip rate 4.2e-7 of writes.
- errcheck.py (results/smoke/errcheck.json, prompt-end states of the 2 prompts): median-over-layers relative state error
  rtn6 0.050, weyl6 0.071, rtn6a 0.286, weyl6a 0.627; with the anchored per-head min/max scale, 96% of values (median
  layer) fall on the zero code (anchor scale median ~0.0155 vs |state| median ~3e-4, 99th pct ~0.006-0.02).
  The anchored arms run as registered (per-head scale from calibration); this is the design's behaviour, not a code fault
  (sanity 4-5 pass; anchored codes reconstruct exactly).
- score.py --results results/smoke: per_unit.jsonl parsed, lock_ok true, prereg sha256 db56c02b...; verdict "none",
  problem "no ```predictions block with rows in prereg.md" - expected: feasibility prereg, no win / kill rows.
- metrics.json conditions on the smoke run: (a) evaluated (both 0 acc at 1K), (b) NaN (2 of 4 cells not in smoke),
  (c) evaluated for reused arms (clock needs >= 4 stamps; the 1K smoke has 2).

## Re-smoke after a code fix (E-0072-smoke2, 2026-12-09)
Full-run chain-b (weyl6 first) failed rc 1: run72.py loaded --anchor for every arm and results/anchor.pt did not exist
yet (chain-a was still calibrating). Fix: run72.py loads the anchor only for anchored arms. Re-smoke: weyl6, 2 items,
cap 1024, --anchor pointing at a missing file -> ran, both capped (as fp, pace48, gga+pw-rtn, rtn6 at 1K), 6.37506
b/value, round trip exact; analysis.py and score.py rerun on results/smoke (lock_ok, only the expected "no predictions
block" problem). launch.sh now names the relaunch E-0072-chain-b2; finalize.sh reads chain-a and chain-b2.
Code hash after the fix: 91b42338ce8eb497802a51e2292ae625e0775ba283f5ade8289cfbf776b3ffab
