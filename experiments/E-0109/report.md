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
- Accuracy / oracle / bootstrap results are missing (runs in progress).
