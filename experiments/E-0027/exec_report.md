# E-0027 exec report (status: done, outcome I)

**Question.** At equal memory, does the KV-cache-lean minus weight-lean exact-match gap on a 16K UUID-retrieval task change sign, or by more than 5 points, when the gold record appears twice?

**Done so far.** I edited `tests/rloop/t14_redund.py` in the search repo, which is the repository root for these jobs. It now takes `--rung A|B`, has `--plan-only` and `--plan-out`, writes the `rung` field into each row, and always creates the output directory. I added `tests/rloop/t14_analyze.py` with `--selftest`, `--gate` and `--analyze` modes. Copies of both are in `code/`.
- Plan-only run on CPU: `results/plan.json` was written before any model load. The memory band holds for every arm.

| rung | arm | raised layers | GiB | slack to cap (GiB) |
|---|---|---|---|---|
| A | W_lean | 17 | 5.1412 | 0.0138 |
| A | KVq_lean | 30 | 5.1543 | 0.0007 |
| B | W_lean | 8 | 5.7477 | 0.0143 |
| B | KVq_lean | 21 | 5.7607 | 0.0013 |
- One-item GPU smoke (`results/jobs/*smoke.log`; its rows are in `/data-store1/leesangjun/SSD/SJ/actquant_rloop/T14/smoke.jsonl`): all three arms ran all three conditions at 15,943 tokens, and every expected field is present.
  - fp16 answered verbosely on 2 of 3 conditions, so the parser scored them wrong (exact = 0). Sanity check (a) at 400 items and gate G0 will decide whether this matters. I did not change the locked probe.
- Self-test of the analysis script (CPU, `results/logs/selftest_f.txt`): passed. A planted R−S of +0.15 met the win rows, and a planted null met the kill row.

**Launched detached (job command, SLURM, 1 GPU each).** The rows go to `results/rows/<name>.jsonl`:
`fp16` (n=400), and `W_lean_A`, `KVq_lean_A`, `W_lean_B`, `KVq_lean_B` (pilot, n=30 each).

**Remaining after the wait.**
1. Run `python tests/rloop/t14_analyze.py --gate <results>` to check G0 to G3.
2. Finish items 31 to 400 for the two lean arms of the chosen rung. Rerunning the same command with `--n 400` resumes from the pilot rows.
3. Run `--analyze` and the sanity checks, then write `metrics.json`, `per_unit.jsonl`, the figures and the final report.

## Commands
Each job is `python -m rloop --root <rloop> job --exp E-0027 --name <arm> -- bash cpu_job.sh "pip install -q --no-deps <wheels> && python3 -u tests/rloop/t14_redund.py --arm <arm> --rung <A|B> --n <30|400> --out results/rows/<name>.jsonl --plan-out results/plan_<name>.json"`.

## Deviations
- None from the prereg so far.
- The `--plan-only` run and the smoke run used `--smoke`/`--n 1`, with outputs in `/data-store1/leesangjun/SSD/SJ/actquant_rloop/T14/`.

## Final results (outcome I: gate G0 failed; the lean arms were not extended past the 30-item pilot)
All jobs finished with rc 0 (`results/jobs.jsonl`). Gate output is in `results/logs/gate.json` and the diagnostic is in `results/logs/g0_diagnostic.txt`.

| quantity | prereg | observed |
|---|---|---|
| fp16 exact match, first 30 items (S_early / S_late / R) | at least 27 of 30 each (G0) | 14 / 16 / 12 of 30, so G0 failed |
| fp16 exact match, 400 items (S_early / S_late / R) | at least 0.90 each (sanity a) | 0.350 / 0.370 / 0.3075, so sanity (a) failed |
| W_lean mean single-copy exact match, 30 items | rung A in [0.15, 0.85] | rung A 0.300, rung B 0.067 |
| KVq_lean mean single-copy exact match, 30 items | rung A in [0.15, 0.85] | rung A 0.000, rung B 0.000 |
| sanity (e): fp16 log-probability, 5 repeated items | identical | max absolute difference 0.0 |

- Gates G1, G2: not passed. KVq_lean has a mean single-copy exact match of 0.0 at both rungs.
- Single seed (greedy decoding, one item set). The 400 fp16 items had 1200 scored rows.
- fp16 failure classes (`g0_diagnostic.txt`): 411 exact, 779 with a UUID inside a verbose answer such as "The value for the key ... is ...". The parser requires the UUID at the start, so these count as wrong. 3 had a correct prefix and then went wrong, and 7 were wrong from the first character.
- Per the decision rule, the outcome is I. The S, R and R−S contrast was not computed, so `metrics.json` and the figures were not produced. The G0 failure comes mainly from the answer format and the strict parser, not from retrieval failure. This is a factual observation only.
- Sanity (b) and (d) are asserted inside the probe and passed, since the runs completed. (c) passed (plan.json written before decoding, memory bands held).

## Fix round 1 (missing metrics.json / per_unit.jsonl)
- Wrote `results/metrics.json` and `results/per_unit.jsonl`. They hold exact match per condition: fp16 over 400 items, and W_lean and KVq_lean at rung A over the 30 pilot items only.
- The `contrast` scalars come from the 30-item rung A pilot (`results/pilot_rungA_contrast.json`), computed with `t14_analyze.py contrast()` on the login node. They are not the registered 400-item contrast, because gate G0 stopped the run:
  - `reversal_resolved` = 0
  - `interaction_dist_lo` = 0.117
  - `interaction_abs_hi` = 0.367
  - S = −0.300 and R = −0.533 (KVq_lean minus W_lean exact match; 30 items, one seed).
- These numbers are in the pilot band where KVq_lean scores 0.0 and the gate failed, so the verdict rows must not be read as a promote or kill. The decision stays outcome I.
- The precheck now lists only: contrast has 1 unit and 30 items against the registered size, which is a reported deviation.
- `sanity_test_passed` stays false. Sanity (a), fp16 exact match of at least 0.90, failed at 0.35, 0.37 and 0.3075. Checks (b) to (f) passed.
