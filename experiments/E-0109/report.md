status: running        # runs launched, oracle + table pending

# Report {id}
<!-- Created at the start of the executor call and updated at every milestone; the PI reads only this page. -->

## Milestones
- [x] code written (code/: calib_gga_b.py, calib.sh, bytes109.py, prod109.sh, oracle109.sh, oracle109.py, analyze109.py, job109.sh, x109.sh, env109.sh)
- [ ] sanity test (result)
- [ ] smoke through the production scorer (1-2 units; per_unit.jsonl written; score.py runs)
- [x] full run launched: E-0109-prodG5 (gs15 GPU 6), E-0109-prodG6 (gs15 GPU 1): MATH e90 then ZebraLogic, each; K3G3 not run (see Deviations)
- [ ] done (results/per_unit.jsonl complete; `python scripts/score.py` output saved as verdict.json)

## Against published work
<!-- PI, at close, from the audit's `published` lines: published vs our value, difference and tolerance,
reproduction status; for settings that cannot be compared, the difference and the claim still open -->

## Calls
- 2026-12-13 · exec_1 · GGA plans b5/b6 calibrated (~5 min each), bytes computed, K3G5/K3G6 production launched (detached), oracle + analysis scripts written · code/*, results/bytes.json, jobs.jsonl
<!-- one line per executor call: date · what it did · files changed -->

## Breakdown and outputs
<!-- score.py per-level table (every Breakdown factor); failure types counted in the outputs; 2-3 quoted examples per
arm (a win, a loss) with their signals -->

## Deviations from the prereg
<!-- each: what, registered, ran, does it change what the win / kill rows compare -->

## Problems / what a fix round needs

## Cleanup
<!-- deleted (paths, size); left on purpose (path, why) -->

## exec_1 (state at handover)
### Plans (calibration identical to E-0067 except the budget; gs15 /SSD/actquant_rloop/E-0109/gga_plan_b{5,6}.pt/.json)
| plan | heads at 2/4/6/8/16 b | state bytes/seq, no PW | bits/value | + PW8 queue bytes/seq | bits/value |
|---|---|---|---|---|---|
| GGA@4 (E-0067, K3S5) | 356/154/160/66/32 | 7,465,984 | 4.747 | 9,088,096 (8.67 MiB) | 5.778 |
| GGA@5 | 198/195/168/175/32 | 8,917,504 | 5.670 | 10,539,616 (10.05 MiB) | 6.701 |
| GGA@6 | 0/282/204/250/32 | 10,338,304 | 6.573 | 11,960,416 (11.41 MiB) | 7.604 |
(statecodecs.bytes_formula, 768 GDN heads; results/bytes.json. State bytes are length independent; KV3 g128 bytes are the same for all K3 arms.)
### Runs
- Arms: K3G5 / K3G6 = arm K3S5 code path with env E67 -> /SSD/actquant_rloop/E-0109/e67_b{5,6} (symlink results/gga_plan.pt -> the new plan); no existing code changed. Same run98v / run108z, cap 16,384, sampler as exec_17.
- Outputs: gs15 /SSD/actquant_rloop/E-0109/math/K3G{5,6}_e90.jsonl, zebra_G{5,6}/zebra/K3S5.jsonl (file name is the code-path arm; arm = K3G*). Logs in .../logs/. At handover MATH was ~4K tok/s per arm (K3S5 e90 took ~12 min earlier, zebra ~17 min).
### NOT done (hand-over)
1. Wait for the runs (end lines in gs15 E-0109/jobs.jsonl).
2. Codec oracle on 2 items: `x109.sh run E-0109-oracle <free gpu> "bash /SSD/actquant_rloop/E-0109/code/oracle109.sh"` (test98v dump with the plan override + oracle109.py with E109_PLAN). No GPU was free for it while both arms ran. Untested scripts.
3. Table: `x109.sh sh` in tf5 env: `python $X/code/analyze109.py` (cd $TF5, PYTHONPATH incl. E-0067 code); untested; K / K3S5 / A0 comparator rows read from E-0098 x17 prod and E-0108 zebra_prod.
## Deviations from the prereg
- K3G3 not run: statequant GGA asserts `bits in (4, 5, 6)` (methods_ext/gga.py:101); budget 3 would need a change to read-only library code.
- Table MB/seq lists state (+PW8) only; KV bytes are identical for all K3 arms.
## Problems
- (resolved in exec_2)

## exec_2
### Runs
All four production runs (G5/G6 MATH e90 200 items + ZebraLogic 100 items each) ended rc 0; nothing relaunched. Outputs on gs15 /SSD/actquant_rloop/E-0109/{math,zebra_G5,zebra_G6}.
### Codec oracle (2 items, 1024 tokens, GPU 1 then GPU 2; b5 first attempt failed with vLLM "no memory for KV cache" at startup, rerun as E-0109-oracle-b5 passed)
| plan | KV k/v differ | prefill state differ | decode state values differing | heads differing | max abs diff (ref max abs) | PW queue differ |
|---|---|---|---|---|---|---|
| GGA@5 | 0 / 0 | 0 of 3.1M | 1,935 of 18.9M (0.010%) | 16 of 1152 | 2.2e-4 (7.77) | 0 |
| GGA@6 | 0 / 0 | 0 of 3.1M | 1,607 of 18.9M (0.009%) | 10 of 1152 | 6.5e-4 (7.39) | 0 |
Stored codes equal fit_codes with the plan except a handful of values in a few heads (decode); size is tiny relative to the code step, consistent with reduction-order differences. I did not isolate the cause beyond that.
### Table (results/table.md; K / K3S5 / A0 rows from E-0098 x17 prod and E-0108 zebra_prod; bins by A0 output length; paired bootstrap 10,000, seed 0)
**MATH e90 (n=200)**
| arm | acc | cap rate | state MB/seq (+PW8) | <4K (29) | 4-8K (45) | 8-16K (37) | A0-cap (89) |
|---|---|---|---|---|---|---|---|
| A0 | .535 | .445 | - | 1.000 | .978 | .919 | .000 |
| K | .530 | .450 | 0 | .966 | .956 | .649 | .124 |
| K3S5 | .505 | .475 | 8.67 | .966 | .933 | .595 | .101 |
| K3G5 | .535 | .445 | 10.05 | 1.000 | .933 | .649 | .135 |
| K3G6 | .520 | .465 | 11.41 | .966 | .933 | .595 | .135 |
K3G5-K3S5 +0.030 [-0.020,+0.085]; K3G5-K +0.005 [-0.045,+0.060]; K3G6-K3S5 +0.015 [-0.035,+0.070]; K3G6-K -0.010 [-0.060,+0.040].

**ZebraLogic (n=100, cell acc)**
| arm | acc | cap rate | MB | <10K (25) | 10-13K (19) | 13-16K (18) | A0-cap (38) |
|---|---|---|---|---|---|---|---|
| A0 | .619 | .380 | - | 1.000 | .997 | .997 | .000 |
| K | .589 | .420 | 0 | .958 | .895 | .664 | .158 |
| K3S5 | .449 | .560 | 8.67 | .998 | .579 | .389 | .052 |
| K3G5 | .479 | .530 | 10.05 | .917 | .682 | .444 | .104 |
| K3G6 | .467 | .520 | 11.41 | .958 | .778 | .386 | .026 |
K3G5-K3S5 +0.030 [-0.060,+0.118]; K3G5-K -0.111 [-0.200,-0.021]; K3G6-K3S5 +0.018 [-0.050,+0.086]; K3G6-K -0.122 [-0.211,-0.042].

MB = state + PW8 queue per sequence (length independent); KV3 g128 bytes are identical across K3 arms and not listed.
### Conclusion
A higher GGA budget does not clearly close the long-output gap. On MATH, G5 (+1.38 MiB over S5, +16%) is nominally back to K/A0 pooled accuracy, but the CIs include 0 against S5. On ZebraLogic the G5/G6 gains over S5 are +0.02 to +0.03 (CIs include 0) and both stay about 0.11-0.12 below K (CI excludes 0), with the 10-16K bins still far below K. G6 is no better than G5 at +1.36 MiB more. The remaining gap sits in the 8-16K / 10-16K bins and looks like the state quantization itself, not the budget. Single run, n=100-200, so small effects are not resolved.
### Deviations / problems
- K3G3 not run (see exec_1). Oracle b5 needed one rerun (startup memory error, not a codec issue). Table computed on gs15 CPU (CUDA_VISIBLE_DEVICES empty).
