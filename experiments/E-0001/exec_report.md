# E-0001 exec report: fresh-item inventory, historical replay audit, and the joint §7 operating characteristic (iteration 3, S7, round 1)

**Summary.** I fixed all four blocking issues from audit round 0 (`audit_feedback.md`) and reran the inventory and the audit on CPU through the job command. The prereg is untouched.
- **Outcome: still I (inconclusive).** The grid arm has no verdict outputs (HELMET-200 + LongBench-16K) at any of the 10 budgets, and no independent arm has complete verdict-set contrasts.
- **Inventory: one more zero task.** With demo-seen questions now excluded, kilt_popqa drops from 3 eligible fresh clusters to 0. Twelve required tasks now have 0 eligible clusters (previously 11). No required task has unresolved rows, and no input was unreadable.
- **Exploratory proxy: KA5 now passes.** KA5 is the planted-arm check, run on the exploratory proxy (HELMET-50 + LongBench-16K residuals; not the decision design). The maximum gap between simulated and analytic PASS probability is 0.0497 (limit 0.05), checked on all 3 seeds. The proxy class is C on every seed.

Interpretation is left to S8. The prereg (`prereg.md`, `prereg.lock`) is unchanged.

**Question (from the prereg).** How many eligible fresh verdict items exist per task? And how large a margin over the stronger baseline would the full §7 rule detect with 80% joint power?

## 1. What changed in round 1 (one entry per blocking issue)

| # | audit issue | fix |
|---|---|---|
| 1 | Logs for the seven jobs in `jobs.jsonl` were reported missing | All logs and sbatch files exist in `results/jobs/`. The new `code/jobs_manifest.py` writes `results/jobs_manifest.json`, which records for every job: log path, size, sha256, T0/T1 markers, traceback tail (the smoke failures), last progress line, and the output files each successful run owns (with sha256). Round-0 outputs moved to `results/round0/`. |
| 2 | Freshness was weakly verified | New `e0001_inventory_v2.py`. A HELMET output group is accepted only by one of these routes: **(a)** every stored prompt hash is reproduced, at 16K or (new) by rebuilding prompts at the group's own length; **(b)** stored source ids equal one candidate's selected ids row by row (msmarco); **(c)** every candidate setting with the right row count selects the identical key multiset and no candidate failed to load. Partial hash agreement maps only the matching rows; the rest are counted as unresolved. Ambiguous groups expose the union of candidate keys and are counted as unresolved. Unreadable files or lines are now recorded (`_unreadable_files`), and the audit turns any of them into outcome I. Demo-seen questions, including popqa demos scanned at its other-length settings, are excluded from the verified-fresh count. |
| 3 | Sampling units changed | `cluster_map.json` now exports the inventory union-find cluster id for LongBench (shared document or query = one cluster). `e0001_audit_v2.py` keeps every row: rows are keyed by (prompt hash, occurrence index) and paired across arms in occurrence order. Every resampling build checks that the complete row multiset per task is identical across all arms and budgets; it raises instead of intersecting. The deduplicated convention stays local to the C-0001 interval replay (KA2b). |
| 4 | The sanity gate could be bypassed | KA4–KA6 now run inside `run_design()` on the same data and sampling design as the decision they gate. The primary outcome is assigned only after every check, and any failure gives I. All 3 seeds' KA5 curves, false-loss curves and the planted gains per budget are saved. In this run the primary design was never reached, because outcome I came from the ordered checks. |

## 2. Commands (all from the repository root, CPU only, 0 GPU)

```
/login2-data/leesangjun/SJ/actquant/rloop/.venv/bin/python -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop job --exp E-0001 --gpus 0 \
  --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "<cmd>"
```

| job (SLURM id) | `<cmd>` | rc | wall s |
|---|---|---|---|
| 210338_e35789 (1698196) | `SMOKE=1 SKIP_RESCORE=1 python3 -u tests/rloop/e0001_inventory_v2.py …/results/smoke_v2` | 0 (showed 3 ambiguous json_kv groups → added the per-length hash fallback) | ≈ 240 run |
| 211444_b5d233 (1698284) | same, after the fallback | 0 (all groups resolved) | see jobs.jsonl |
| 211446_9542fc (1698285) | `python3 -u tests/rloop/e0001_audit_v2.py …/results/smoke_v2_audit --smoke --R 200` | 0 | see jobs.jsonl |
| 212501_a613dd (1698443) | `SKIP_RESCORE=1 python3 -u tests/rloop/e0001_inventory_v2.py …/results` | 0 | 9355 |
| 002222_b6ba20 | `python3 -u tests/rloop/e0001_audit_v2.py …/results --R 2000` | 0 | ≈ 1980 run |

- **Manually appended job record.** The record for job 1698443 was appended to `jobs.jsonl` by hand. The local wrapper waiting on `sbatch --wait` hit the 2-hour tool limit while the SLURM job kept running. Its wall time comes from the log's `__RLOOP_T0/T1` markers, and the record carries a `note` saying so.
- **Rescoring was not rerun.** `SKIP_RESCORE=1` reuses `results/helmet_rescore.json` from round 0, unchanged; a copy is also in `round0/`. Rescoring does not depend on any code path that changed, and the audit accepts an arm only if `hash_match == n` row by row.

Code: `search/tests/rloop/e0001_inventory_v2.py` and `e0001_audit_v2.py` (new files; the round-0 scripts are untouched). Copies are in `code/`.

## 3. Results (factual)

### 3.1 Inventory v2 (eligible = verified fresh clusters, demo-seen excluded)

**Group resolution (115 HELMET output groups):**

| how the group was resolved | groups |
|---|---|
| hash-verified at 16K | 66 |
| hash-verified at 32K | 10 |
| hash-verified at 64K | 5 |
| id-verified (msmarco) | 4 |
| all matching candidate settings select identical keys | 30 |
| ambiguous / partial / unresolved | 0 |

Of the 30 groups in the "identical keys" row, 12 had exactly one candidate setting with the right row count. For those 12, the agreement is unique among the candidates rather than a proven row identity.

**Other inputs:**
- Unreadable files: 0.
- Rows with a hash but no task name and no HELMET match: 17,588. These are RULER and probe files; they are reported but cannot be attributed to a task.

**Eligible clusters per task:**

| task | eligible (round 1) | round 0 | unresolved rows |
|---|---|---|---|
| H:json_kv | 373 | 373 | 0 |
| H:kilt_nq | 792 | 792 | 0 |
| H:kilt_triviaqa | 756 | 756 | 0 |
| H:kilt_hotpotqa | 753 | 753 | 0 |
| H:kilt_popqa | **0** (3 not exposed, all seen as demos) | 3 | 0 |
| H:icl_banking77 | 2375 | 2375 | 0 |
| H:icl_clinic150 | 2392 | 2392 | 0 |
| H:msmarco, icl_trec_coarse, icl_trec_fine | 0 | 0 | 0 |
| all 8 LongBench-16K tasks | 0 | 0 | 0 |

KA1 (seeded used items and re-insertion) passes: 20/20 seeded items flagged; eligible kilt_nq stays 792 → 792 and qasper 0 → 0 after re-insertion.

### 3.2 Known-answer tests and outcome

| check | result |
|---|---|
| KA2a: recorded scores reproduced exactly | pass |
| KA2b: C-0001 intervals within ±0.05 | pass. 5.155: +0.867 [0.113, 1.597]; 5.762: +1.056 [0.382, 1.753] |
| KA3: arm vs itself gives 0 | pass. Max \|est\| = 0, max SE = 0 |
| Ordered outcome checks | **I**. Grid HELMET-200 outputs are missing at all 10 budgets. The B condition (12 zero-eligible tasks) also holds but is superseded by I. |
| KA4–KA6 on the primary design | not reached, because the outcome is I from the ordered checks |

### 3.3 Exploratory proxy (deviation D1; does not feed the outcome)

**Setup.** HELMET-50 + LongBench-16K residuals, resampled at verdict size; R = 2000 replicates per point; seeds 1–3.

**Row multisets.** All 5 independent arms passed the identical-row-multiset check against both knapsack and grid at every budget, so no arm was excluded.

**Known-answer tests on the proxy:**
- KA4 (recentring): pass in every cell.
- KA5 (planted arm vs analytic): pass. The maximum |simulated − analytic| PASS probability per seed is 0.0497, 0.0435 and 0.0409 (limit 0.05). The planted gain is 1.00–1.23 macro points per budget.
- KA6 (seed agreement): pass. The class is C on all 3 seeds.

**δ80 per source arm.** δ80 is the margin over the stronger baseline at the two target budgets (macro points) at which joint power reaches 0.8. False loss is P(≥1 Holm-significant loss among the 16 non-target contrasts) at δ = 0.

| source arm | δ80, gap scenario (seeds 1/2/3) | δ80 range over gap_lo / gap_hi | false loss at δ = 0 (Holm) | unadjusted false loss |
|---|---|---|---|---|
| s0le | 1.40 / 1.39 / 1.40 | 1.38–1.55 | 0.032–0.036 | 0.37–0.38 |
| rjsd | 1.68 / 1.65 / 1.66 | 1.60–1.68 | 0.033–0.045 | 0.39 |
| sgap | 1.45 / 1.46 / 1.45 | 1.44–1.53 | 0.042–0.044 | 0.37–0.40 |
| genome | 1.57 / 1.58 / 1.56 | 1.56–1.60 | 0.038–0.039 | 0.38–0.40 |
| cpf | 1.77 / 1.74 / 1.76 | 1.72–1.78 | 0.023–0.034 | 0.33–0.36 |

- **Proxy class.** C on all seeds: median δ80 is 1.56–1.58, and median false loss is 0.033–0.039.
- **Strongest simple baseline** (independence-assumption normal power with C-0001 SEs): δ80 = 1.32, false loss = 0.028.
- **Knapsack − grid gap** (HELMET-50 + LongBench-16K, macro points, 95% cluster-bootstrap CI): +2.68 [1.34, 4.03] at 5.155 and +0.84 [−0.32, 1.88] at 5.762.

### 3.4 S1 replay audit

110 valid pairs were audited and 0 were disqualified. Per-task discordant-row tables are in `results/audit.json:S1_discordant`. The rows are now keyed with multiplicities preserved.

## 4. Deviations from the prereg

- **D1. Exploratory proxy (§3.3).** Not in the prereg. It is labelled exploratory, never feeds the outcome, and is where KA4–KA6 were exercised.
- **D2. CPU budget exceeded.** The prereg allows CPU ≤ 4 h. Round 0 used 6.71 h of job wall time; round 1 added about 3.5 h, mostly the 2.6 h inventory rebuild.
- **D3. Smoke mode.** Smoke runs used SMOKE mode (a task subset, R = 200) rather than one item.
- **D4. Implementation choices** where the prereg was silent:
  - the identity routes for group resolution (§1);
  - the per-length hash fallback, limited to 9,000 s;
  - LongBench resampling units are the inventory clusters;
  - duplicate rows are paired by occurrence order;
  - rows with a hash but no task name are reported but not counted as task-unresolved.
- **D5. Hand-written job record.** The `jobs.jsonl` record for job 1698443 was appended manually (§2).

## 5. Files changed outside `experiments/E-0001`

- `search/tests/rloop/e0001_inventory_v2.py` (new)
- `search/tests/rloop/e0001_audit_v2.py` (new)
- `search/PROJECT.md`: one dated pointer line inserted before "- Next: stop selection-only variants;".
