# E-0049 smoke (run E-0049-smoke2, gs15 GPU 0, RTXPro6000, tf5 image, attn sdpa; log results/logs/E-0049-smoke2.log)

The smoke ran the same calib.py / run.py / finalize.py as the full run, at small sizes:
- calib: 2 of 32 segments, 64 snapshots, `--check`
- run: 2 MATH-500 items (192-token trace, 96-token generation), 2 lookups (4K, 16K)

## Sanity tests (expected / actual / tolerance)
| test | expected | actual | tolerance | pass |
|---|---|---|---|---|
| Eq. 6 adjoint vs autograd (layer 0, t=1999, fixed activations) | rel err 0 | 3.5e-8 | < 1e-4 | yes |
| my fp32 readout o_t = S_tᵀq_t vs the model's core_attn_out (layer 0, every 64th token) | rel err 0 | 2.3e-3 max | < 1e-2 (bf16 model path) | yes |
| fp arm (stepwise fp32 path) vs stock chunk forward, 192-token trace | identical NLL / KL 0 | NLL 0.13630 vs 0.13663; KL 2.6e-4; top-1 agreement 1.0; max abs Δ log p(target) 0.065 | KL < 1e-3, top-1 = 1 | yes |
| quantizer: S_0 relative error, item 31 | naive INT4 > STEP INT4 > STEP INT6 (2 bits ≈ 4x) | naive4 0.237, uni4 0.093, uni6 0.021 | ordering | yes |
| GGA@4 histogram vs paper Table 2 (4B: 369/139/151/77/32) | close | 344/168/168/56/32 (2-segment calibration) | qualitative | yes |
| greedy text of every arm | coherent | yes (examples in log) | — | yes |

## Production scorer on the smoke
`python scripts/score.py experiments/E-0049 --results results/smoke` (results/smoke/score.json):
- verdict hold, problems [], lock_ok true
- win gga_minus_uniform_nll_4bit = +0.00237 (n=1 aggregate) not met
- kill gga_minus_uniform_nll_4bit_lower95 = −0.01125 not met
- 146 per_unit rows, each with by = {model, state_bits, task, context_length}

Timing on 10 arms per batch row set:
- teacher-forced: ≈ 29 ms per trace token
- free generation: ≈ 62 ms per token
- lookup: 4 s at 4K, 13 s at 16K
- calibration: ≈ 9 s per segment containing snapshots

## Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`)
- smoke2 ran on `0201531fe38bf80452aa37634f6b46c97960ff21bc7568bae2ca0d4835b80018` (smoke v1 = 4b003264…, before the parity check was added).
- After the smoke, only code/finalize.sh was added. It pulls the results, checks completeness and calls the smoke-tested finalize.py, and is never part of a job. Hash with it: `38ffc05d036037bd9e82df1a8fc4176bff4622c09de1127acb36d9941a6678bd`.

## v2 scoring contract (exec_3 fix round, 2026-12-09; no GPU, re-scored the existing smoke rows)
- Change: code/finalize.py writes the registered rows per item (unit `m<idx>@<bits>`). It also adds `trace_nll_4bit` /
  `trace_nll_6bit` rows (one per item and arm) and a bit-accounting table. code/finalize.sh gained `NO_PULL=1`.
  The v1 files are kept as smoke/per_unit.v1.jsonl and smoke/score.v1.json.
- `python3 code/finalize.py --res results/smoke` → rc 0, 169 rows, 2 tf items (idx 31, 131).
- `python scripts/score.py experiments/E-0049 --results results/smoke`: verdict hold (2 items), problems [], lock_ok.
  - win row: value +0.002370, n 2, ci95 [−0.00458, +0.00932]
  - kill row: value −0.011254, n 2
- Known-answer contrast, recomputed independently from the `trace_nll_4bit` rows:
  - d(m131) = gga4 − uni4 = +0.0093209 and d(m31) = −0.0045813
  - mean = +0.0023698, which equals the win value (sign +, size 0.00237)
  - mean − 1.96·sd/√2 = −0.0112544, which equals the kill value
  - Expected = actual, tolerance 1e-12.
- Code hash after the change: 93bb884c42b53988c53d1bfab4a5720b17ae068854b20029a17592679f6f9a8b

## Fix round exec_5 (audit_2, 2026-12-08 22:08-22:12 UTC): byte-matched arms (runs E-0049-bm-smoke, E-0049-bm-smoke2; gs15 GPU 6, container 163f1ef530de, tf5 stack, sdpa)
New code: code/bytealloc.py (CPU, byte-accounted two-stage DP -> results/calib/alloc_bytes.json), code/rowimpact.py
(regenerates results/calib/w.pt, lost with the old asset folder), code/run_bm.py (teacher-forced phase on the saved
traces for arms fp, uni4, gga4, gga4_bm, gga4_bm_eq, uni6, gga6_bm), code/job.sh, code/finalize.py (registered rows now
read gga4_bm − uni4 from the tf_bm batch; nominal pair kept as `*_nominal` rows). common49.py: NAS paths -> SSD paths.
The previous v2 smoke files are kept as smoke/per_unit.v2.jsonl and smoke/score.v2.json.

| test | expected | actual | tolerance | pass |
|---|---|---|---|---|
| rowimpact.py segment starts = alloc.json `starts` | equal | equal (assert) | exact | yes |
| regenerated w range vs the original run (report: [0.43, 4.06]) | [0.43, 4.06] | [0.43097, 4.06309] | 2 decimals | yes |
| byte budget gga4_bm / gga4_bm_eq vs uni4 (stored bits/value) | ≤ 4.2500 | 4.2500 / 4.2498 | ≤ budget | yes |
| byte budget gga6_bm vs uni6 | ≤ 6.2500 | 6.2500 | ≤ budget | yes |
| reproduction item m0 (saved tf batch vs tf_bm batch): uni4 / gga4 / fp NLL | 0.206668 / 0.181965 / 0.151616 | 0.2067 / 0.1820 / 0.1516 (log, 4 d.p.) | 1e-3 | yes |
| reproduction item m17: uni4 / gga4 (report: 0.2601 / 0.2515) | 0.2601 / 0.2515 | 0.2601 / 0.2515 | 1e-3 | yes |

Production scorer (2 items m0, m17; `python3 code/finalize.py --res results/smoke`, rc 0, 244 rows;
`python scripts/score.py experiments/E-0049 --results results/smoke` -> results/smoke/score.json):
- verdict hold, problems [], lock_ok true, units_short {}
- win gga_minus_uniform_nll_4bit = +0.0092847 (n 2), ci95 [−0.004541, +0.023110], not met
- kill gga_minus_uniform_nll_4bit_lower95 = −0.0178131 (n 2), not met

Known-answer contrast (from the tf_bm rows, independently):
- d(m0) = gga4_bm − uni4 = 0.2021307 − 0.2066676 = −0.0045407; d(m17) = 0.2832 − 0.2601 = +0.0231102
- registered win value = mean d = +0.0092847 (sign +, size 0.00928) = scorer value
- registered kill value = mean − 1.96·sd/√2 = 0.0092847 − 1.96·0.0138255 = −0.0178131 = scorer value; tolerance 1e-9.

Timing: 42 s per 2048-token trace with 7 arms (one process per GPU).
Code hash of smoke2 (= current run_bm.py / common49.py / finalize.py): `9cd6c747b4083c16bd3c6a6ac101cc8874dccc1de0378fbfcf5f1b01fbf19791`.
After the smoke only code/launch_bm.sh and code/finalize.sh (no job code) were added/changed: full-run hash
`201e3ea29811004925070e07371581a43691865603dc97810f6c2305e70c42f1`.
