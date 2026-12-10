# E-0090 smoke (phase A)

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum` in experiments/E-0090): 1f7ba1a38df35e80b715c6f27d8106bf5c9ffd2e94047879a033881b0b2d988f
(hybrid90.py sha256 b295921b7f2f490f...; the smoke jobs ran this exact hybrid90.py; finalize90.py / known_answer.py / launch_a.sh / finalize.sh
were written or fixed while the jobs ran and the smoke finalize + score.py were re-run on the final code.)

## Sanity / known-answer (code/known_answer.py, CPU; results/smoke/known_answer.out) — ALL OK
| check | expected | actual | tolerance |
|---|---|---|---|
| Sess90 (per-layer K/V bits) vs e61.Sess61 (E-0084/E-0087 KIVI rule), K3/V3, K4/V2, K2/V4, padded row | bit-identical | identical (True x3) | exact |
| prog switch at call 0 (KV4 -> re-quantize stored to KV2) | = Sess61 KV4 then KV2 on stored values | identical, switched {call 0, T 200} | exact |
| payload KV4 / KV3 / KV2 at S = 32 + 1024 (8 layers x 2 x 4 heads x 256) | 11534336 / 9437184 / 7340032 B | same | exact |
| payload BF16 at S = 1056 | 34603008 B | same | exact |
| prog payload s=512, L=1024 | max(KV4(p+s), KV2(p+L)) = 7340032 | 7340032 | exact |

**Known-answer contrast**: arm A acc [1,1,0,1,1], arm B [0,1,0,0,1] -> registered paired difference A - B = +0.40 (2/5), A-only 2, B-only 0,
sign test p = .5; finalize90.paired returned diff +0.40, [0.0, 0.8], 2/0, p .5 (sign and size as predicted).

## Production path, 2 smoke items (MATH train dev, smoke|351 L4, smoke|7425 L5; never in the run), cap 2048 (smoke cap; the run uses 32768)
Jobs E-0090-smoke-A-fp (GPU 0), -kv4 (GPU 3), -kv3kv2 (GPU 7): all EXIT 0. Wall per arm at B=2, 2048 steps: fp 71 s, kv4 89 s, kv3 88 s,
kv2 87 s; peak 8.1 GiB (fp) / 14.7 GiB (W4 arms incl. PACE calibration).
All 8 rows cap_open_think at 2048 tokens (expected at a 2K cap: E-0087 FP median 11.3K tokens on MATH L3-5), so acc 0 everywhere;
the boxed-answer scorer is E-0087's finalize87.score (its known-answer checks passed in E-0087).
Signals differ by arm (median margin fp 8.62, kv4 8.06, kv3 8.44, kv2 7.91); W4 arms first diverge from fp at token 2 / 26 (shared seeds).
Payload (prompt reservation p = 101 for smoke items): fp 32.00, kv4 10.02, kv3 8.03, kv2 6.03 KiB/token; T_3 8.027, T_2.5 7.028.
per_unit.jsonl: 48 rows (4 arms x 2 units x 6 metrics, by level / subject); metrics.json written.

## score.py (`python scripts/score.py experiments/E-0090 --results results/smoke`)
verdict "none"; problems: ["no ```predictions block with rows in prereg.md"] — expected: E-0090 is a measurement with no win / kill rows
(prereg "kind: measurement"); lock_ok true (prereg not yet locked: no prereg.lock file). Full output: results/smoke/score.out.

## Phase B (added after the picks; final code hash 19d6fd985aef6af8c94996f6008674eb22e26d8231dd40e37a8141838ec2188c)
hybrid90.py unchanged (sha256 b295921b7f2f490f..., the same file phase A runs). Changed after the phase-A smoke: finalize90.py (prompt
reservation p via tokenizer ids; tier tolerance 1e-9 relative; tiers recomputed from the run's uniform arms; each unordered phase-B pair
once), new calib90.py / picks90.py / smoke_b.sh / launch_b.sh. The finalize + score.py were re-run on the final code over all 12 smoke arms.
- calib90 smoke (E-0090-smoke-B-calib, 1 sequence, 2 configs): base J .01596, L3 K3 dJ +.00016, L3 K2 dJ +.00043 (K2 > K3 as expected).
  First full calib (E-0090-B-calib) OOM'd at its own 24 GiB cap (held 8 FP sequences on the GPU); fixed (one sequence at a time), re-run
  E-0090-B-calib-r2: EXIT 0, 440 s.
- Phase-B smoke (E-0090-smoke-B-g0/g3/g7, EXIT 0 each): the 8 picks on the 2 smoke items, cap 2048. prog3 / prog25 ran with s = 1024
  (scaled into the smoke cap): info.json switched = {call 1024, T 1125} for both (the switch happened once, at generated token 1024).
  Rows: mix3 1 correct (smoke|351, 2026 tokens), all others cap_open_think at 2048. Use-rule tables written: T_3 30 comparisons
  (Bonferroni alpha .0017), T_2.5 14 (alpha .0036) on the smoke rows (prog arms appear at T_2.5 in the smoke only because of s = 1024).
- score.py: same as above (verdict none, only problem "no predictions block": measurement).
