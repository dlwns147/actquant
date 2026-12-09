# E-0068 smoke (exec_1, 2026-12-09)

Code hash at smoke time (`find code -type f | sort | xargs sha256sum | sha256sum` inside experiments/E-0068):
`5995f490bda61da852bbc1bd17227f2ef7ecd162ca9c1aaa4c053acfaa9b41e5`. After the smoke only code/launch.sh and
code/finalize.sh (orchestration; not on the smoke path) were added -> hand-over hash
`eba507e409355fbcb94847585eb790e43a7449ad8f6fbd1596c738fa7318c2aa`. No runner, arm, scorer or finalize68.py change
after the smoke.

## Sanity test (code/sanity68.py; run E-0068-sanity-r2, GPU 4; results/smoke/sanity.json) — 17 / 17 PASS

| test | expected | actual | tol |
|---|---|---|---|
| items: 300 fresh GSM8K test ids | 300 unique, 0 overlap with the 500 ids used before (E-0054/E-0061 subset200, E-0063 draw run by E-0064) | 300 unique, 0 overlap | 0 |
| paired gap known answer (constructed: arm 3/4, ref 1/4) | diff +0.5, arm-only 2, ref-only 0, n 4 | +0.500, 2, 0, 4 | 1e-12 |
| KIVI fq 4-bit ramp 0..15 | max err 0 | 0.0 | 1e-6 |
| KIVI fq 2-bit ramp 0..15 (levels 0,5,10,15) | max err 2 (<= step/2) | 2.0 | 1e-5 |
| AWQ+GPTQ weights rel. Frobenius error | W3 > W4 > 0 | W4 0.1237, W3 0.2646 | 0 |
| W4 grid: distinct values per g128 group (out_proj / o_proj: GPTQ only, no AWQ fold) | <= 16 | 16 | 0 |
| W3 grid, same | <= 8 | 8 | 0 |
| GDN gates in_proj_a / in_proj_b BF16 (48 modules, none in the quantized set) | 48, 0 | 48, 0 | 0 |
| memory68 linear count = quantized linears | 200 tensors, 3,565,158,400 values | same | 0 |
| HybridQuant hook coverage, a1 config | KV hook on the 8 attention layers, state hook on the 24 GDN layers | PASS (exact sets) | 0 |
| a0 session | cache bit-identical | True | 0 |
| a5 session (KIVI KV4, fp32 state), 2048-token cache | state untouched; last 32 tokens untouched; complete groups changed | True / True / True (2016 tokens quantized) | 0 |
| packed W4 g128 (one MLP linear, bitpack + fp16 scale + zero) = formula | 12,533,760 B | 12,533,760 | 1 B |
| packed W3 g128 = formula | 9,584,640 | 9,584,640 | 1 B |
| packed KIVI KV4, one layer, T 2048 = formula | 2,711,552 | 2,711,552 | 1 B |
| packed KIVI KV2, same | 1,679,360 | 1,679,360 | 1 B |
| packed S8 g128 state (codes + fp32 scale + int16 zero) = formula; unpack == fake quant | 548,864 | 548,864, roundtrip ok | 1 B |

First attempt (E-0068-sanity, log results/logs/E-0068-sanity.try1.log) had three wrong expectations in the test
itself (2-bit ramp max error is 2 not 2.5 for integer inputs; AWQ-scaled linears are off-grid by construction because
s folds into the producer, so the grid check moved to the unscaled out_proj / o_proj; the gate count is 48 modules, not
24 layers). Code under test unchanged.

## Smoke through the production runners (code/smoke.sh; 11 jobs E-0068-smoke-*, all EXIT 0)

- GSM8K: 2 TRAIN items (51, 156; E-0066 ids, so the 300 test items stay fresh) x 7 arms x {nothink greedy 1K,
  nothink sample 1K, think sample (cap overridden to 2048 for the smoke only; the full run uses 16384)}.
- Long context: 2 items per task (smoke seeds 68916 / 68816 / 68964 / 68864, not the full-run seeds) x mk / lk x 16K /
  64K x 7 arms.
- finalize68.py on the smoke rows (`--expect_gsm 2 --expect_lc 2`): per_unit.jsonl 213 lines, outputs.jsonl 98 rows,
  problems none. memory68.py: results/smoke/memory.json (PACE resident 6.4375 bits / value from a4's calibration).
- `python scripts/score.py experiments/E-0068 --results results/smoke` (results/smoke/score_smoke.txt): verdict "none",
  lock_ok true, prereg sha256 729f70d1...; its only problem is "no ```predictions block with rows in prereg.md", which
  is the design (measurement prereg: no win / kill rows), so there are no rows to show values for.

Timings and memory (shared GPUs, several smoke jobs per GPU):
| piece | value |
|---|---|
| think 2048 steps, bs 2 | 102-197 s per arm (a1 slowest: per-token hooks) ; peak 8.1-8.2 GiB |
| nothink 1K, bs 2 | 19-62 s per arm x decoder |
| LC 16K, 7 arms per item (5 prefills) | 46-50 s / item, peak 22.6 GiB |
| LC 64K, 7 arms per item | 131-157 s / item, peak 26.3 GiB |

## Known-answer contrast (production output, smoke think rows)
Item 51 (gold 160): a1 answered "160" (correct, </think> at 1081, 1498 tokens); a0 hit the 2048 smoke cap with the
thinking open (cap_open_think). Item 156: both arms capped (wrong). So a1 - a0 on these 2 units = (1 - 0 + 0 - 0) / 2 =
+0.5 with arm-only 1, ref-only 0 (the registered paired difference arm - reference, sign and size as constructed).
finalize68 metrics.json `gsm_think_sample_correct|a1|a0`: n 2, arm 0.5, ref 0.0, diff +0.5, arm_only 1, ref_only 0. Same
for a2 vs a5 (+0.5, 1 / 0) and a3 vs a0 (0.0, 0 / 0). Constructed case in sanity (above): +0.5, 2 / 0.

## Smoke values (2 items; not results)
See results/smoke/tables.md and examples.md. All arms 2/2 on nothink and on every LC task; think at the 2048 smoke cap:
a1, a2, a4 1/2 (item 51 closed), a0, a3, a5, a6 0/2 (both capped).

## Fix round 1 (2026-12-09)
finalize68.py changed (paired think_end_pos table, event-labelled discordant counts); finalize re-run on smoke rows, score.py ok. Code hash now `45ae158c60efb2663f0d44d3b2766d1c7bbef82f7d80c3bb68e3ab73c955e1cc`.
