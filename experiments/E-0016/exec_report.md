# E-0016 execution report — cancelled unrun by its preregistered gate

**Summary.** E-0016 was meant to rerun archived HELMET ICL and KILT RAG verdict items under answer-preserving shuffles. The question was whether the knapsack baseline (the unchanged multiple-choice-knapsack comparator) is more shuffle-stable than `s0le` (the project's J-search pick) on the same items within each original-correctness stratum, at 5.155 and 5.762 GiB. The prereg has a gate: "if E-0012's locked rule falsifies C-0042, this experiment is cancelled unrun." E-0012 has passed audit, and its locked falsifier is met: the agreement sign is opposite to the archived winner at 3 of 4 budgets. So E-0016 was not run. No GPU job was submitted, and no prediction of C-0053 was measured.

## Question (one sentence)
Within the same items and the same original-correctness stratum (both arms wrong, or both arms correct), is the knapsack's shuffle agreement higher than `s0le`'s at 5.155 and 5.762 GiB? (Claim C-0053, a mechanism check that follows from C-0042.)

## Gate check (the only step executed)
- **C-0042** is the hypothesis that the benchmark ranking of compressed configurations follows each configuration's own answer agreement across answer-preserving shuffles. Its locked falsifier in E-0012 has two parts. It is met if the knapsack-vs-`s0le` agreement order is opposite to the archived verdict sign at two or more of 4.548, 5.155, 5.357 and 5.762 GiB. It is also met if every arm's agreement exceeds 0.98.
- **E-0012** is the synthetic shuffle-agreement probe: 201 benchmark-free prompts, each decoded in 4 orders, with Qwen3-8B. Its audit status is `pass: true` after 2 rounds, with 1.36 measured GPU-h, according to `experiments/E-0012/audit.json`.
- The values below come from `experiments/E-0012/results/summary.json`, design `primary_all_prompts_4_orders`. Each arm has one deterministic run.

| Budget (GiB) | Archived winner | Agreement knap / s0le | Δ agreement (knap − s0le) [95 % CI] | Agreement-sign winner | Matches archived? |
|---|---|---|---|---|---|
| 4.548 | s0le | 0.823 / 0.763 | +0.061 [+0.018, +0.104] | knap | no |
| 5.155 | knap | 0.814 / 0.898 | −0.084 [−0.119, −0.050] | s0le | no |
| 5.357 | s0le | 0.902 / 0.767 | +0.135 [+0.096, +0.176] | knap | no |
| 5.762 | knap | 0.848 / 0.845 | +0.003 [−0.033, +0.040] | knap | yes (interval spans 0) |

- Opposite-sign budgets: 3. The threshold is 2 or more, so it is **met**.
- Highest agreement of any arm: 0.902. The 0.98 saturation part of the falsifier is not met, but it does not need to be.
- Gate outcome: **cancelled unrun**, as the prereg says.

## What was not done
- No items were selected.
- No original-order reproduction test was run. That test, which needs at least 98 % reproduction, belongs to the experiment and was never reached.
- No shuffles were decoded.
- No bootstrap was computed.
- Because nothing ran, no known-answer or smoke test was applicable. The only job that went through the job command is the CPU-only gate verification in fix round 1 (below), and the measured compute is 0 GPU-h.

## Commands
Round 0 (original): an inline `python3` snippet on the login node, CPU only, read `../E-0012/results/summary.json` and `../E-0012/audit.json` and wrote `results/gate_check.json`. That snippet was not saved, so the fix round below re-derives every value with a saved script.

Fix round 1 (audit feedback), run from the repository root through the job command on a SLURM CPU partition:
```
cp ../E-0012/results/summary.json ../E-0012/audit.json ../E-0012/prereg.md ../E-0012/prereg.lock \
   ../E-0012/code/e0012_analyze_fix1.py  results/upstream_E-0012/        # run inside experiments/E-0016
/login2-data/leesangjun/SJ/actquant/rloop/.venv/bin/python -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop \
  job --exp E-0016 --gpus 0 --name gate_verify \
  --slurm=--partition=cpu-max10,cpu-max16,cpu-max24 --slurm=--qos=nogpu -- \
  python3 -u experiments/E-0016/code/verify_gate.py /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0016
```
Job log: `results/jobs/20261203-062017_d13a25_gate_verify.log` (SLURM job 1703032, exit code 0, 0 GPU-h).

## Fix round 1: source verification (answers the blocking audit issue)
The auditor could not see E-0012's summary and audit record and asked for them to be supplied and compared against `results/gate_check.json`. Done as follows:

1. **Immutable copies.** `results/upstream_E-0012/` now holds byte-identical copies of E-0012's result summary (`summary.json`), audit record (`audit.json`), preregistration and lock (`prereg.md`, `prereg.lock`), and the analysis script that produced the summary (`e0012_analyze_fix1.py`). `audit_codex_verdict_head.txt` holds the first lines of E-0012's auditor verdict block (`pass: true`, `blocking: []`). The script checks each copy's sha256 against the original file in `experiments/E-0012/`; all five are identical.

   | File | sha256 |
   |---|---|
   | summary.json | afd8a5ef3ba0d59d86e5780854ddc7ba4b0f9e4f45929fc9b202eaa880ac80b4 |
   | audit.json | ab1fd7b30db57e657e6cd87459dc5ad20f6c076c732f13ab1708ca890fc25ff9 |
   | prereg.md | dc472b8dfe79c5128b827c588781b33e3789ff2b9e2680988aefd554f113e0ce (equals the hash stored in E-0012's `prereg.lock`) |
   | e0012_analyze_fix1.py | f027c4a1c5be57dd7ff3bb49856c24861a44b269b055bd92d893ca1c2093cd5e |
   | gate_check.json (round 0, unchanged) | c92026f1190421891e7629e73f02c3f9fae7533aa1f845b60c1996337a392ba2 |

2. **Source selection.** The script reads only the design `primary_all_prompts_4_orders` (201 base prompts × 4 orders), which is the design E-0012's prereg locks. The other design in the summary, `pilot_32_prompts_2_orders`, is not used.
3. **Archived winners from three independent places.** For each budget the archived winner must agree across (a) the `archived_winner` field in E-0012's summary, (b) the `PRED_WIN` constant in E-0012's analysis script, and (c) the text of C-0042's prediction in `knowledge/claims.jsonl` ("higher for the knapsack than for s0le at 5.155 and 5.762 GiB and lower at 4.548 and 5.357 GiB"). All three agree: s0le at 4.548 and 5.357 GiB, knapsack at 5.155 and 5.762 GiB.
4. **Field-by-field comparison.** For each of the four budgets, the script compares both agreement values, the stored difference, a recomputed difference, the 95 % interval, the sign and the archived winner against `gate_check.json` (exact equality of the stored floats). It also compares the number and list of opposite-sign budgets, the maximum agreement, the falsifier decision and every field of the audit record. **Result: 0 mismatches out of 35 checks.** The recomputed falsifier is met (3 opposite-sign budgets: 4.548, 5.155, 5.357 GiB; maximum agreement 0.902, so saturation is not met), and the decision is again `cancelled_unrun`. Full output: `results/gate_verification.json`.

**Job-ledger note.** A first submission of the verification job (SLURM 1702968, `20261203-060954_e9cf70_gate_verify`) asked for no GPU on the default L40S partition. The scheduler held it as pending (reason QOSMinGRES, a GPU partition rejecting a zero-GPU job), so I cancelled it after about 10 minutes. It never started and produced no log. `results/jobs.jsonl` nevertheless records it with `rc: 0`, because the job wrapper did not distinguish a cancellation. That entry should be read as "cancelled, not run"; only the second entry (SLURM 1703032) is the real run. Both used 0 GPU-h.

## Deviations from the prereg
None. The cancellation is the prereg's own gate.

## Note on the prereg's prediction list
The prereg's design names four primary comparisons (both-wrong and both-correct strata, at 5.155 and 5.762 GiB), but its machine-readable predictions block lists only three. The both-correct comparison at 5.155 GiB is missing. Because nothing was measured, this does not affect the cancellation. Any future registration of this design should list all four.

## Sanity-test field
`sanity_test_passed` in the machine-readable block is `false` only because the field is Boolean. The known-answer test (98 % original-order reproduction) was **not run** because of the gate; it neither passed nor failed.

## Results (predicted vs observed)
| Metric | Group | Predicted | Observed |
|---|---|---|---|
| delta_agree_both_wrong_5762 | knapsack_minus_s0le_5762 | > 0.0 | not measured (gate) |
| delta_agree_both_wrong_5155 | knapsack_minus_s0le_5155 | > 0.0 | not measured (gate) |
| delta_agree_both_correct_5762 | knapsack_minus_s0le_5762 | > 0.0 | not measured (gate) |

## Files
- `results/gate_check.json`: the E-0012 per-budget values, its audit record, the falsifier test and the decision (round 0, unchanged).
- `results/upstream_E-0012/`: byte-identical copies of the E-0012 source files listed above.
- `code/verify_gate.py`: the script that re-derives the gate from those copies and compares it with `gate_check.json`.
- `results/gate_verification.json`: input hashes, per-budget checks, the recomputed falsifier and the decision.
- `results/jobs.jsonl`, `results/jobs/`: the job ledger and log of the verification run.
- `results/metrics.json`: the prereg metrics with empty per-seed lists, because nothing was measured.
- `results/figures.yaml`: an empty list, because there are no figures.
