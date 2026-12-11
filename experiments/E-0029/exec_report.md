# E-0029 exec report — fix round 1 (done)

E-0029 is a CPU-only census of the stored E-0022 outputs. E-0022 compared 40 random "band-uniform" bit allocations (20 per budget) with the knapsack allocation. This run fixes the round-0 audit's blocking issue and recounts. After the fix there are **143 verified splices** among the failed json_kv lookups in the random draws (round 0: 126), and **0** of 3,162 eligible wrong cap hits were correct at an earlier boundary. The knapsack rows give 0 for both. The known-answer test (with the new regression case) and the engine precheck both passed.

**Question.** Among the stored failures, how many json_kv failures are verified wrong-record splices (C-0110)? How many wrong cap hits were already correct at a frozen earlier boundary (C-0111)?

## What was run
- **Inputs:** the 42 E-0022 output files under `experiments/E-0022/results/p1`: `band_5.155_00..19`, `band_5.762_00..19`, and the knapsack baselines `knap7` and `knap13`. The census also uses the panel manifest `panel_items.jsonl` and the prompt hashes. Input SHA-256 values are in `results/census_summary.json`. In total there are 25,200 rows.
- **Script:** `search/tests/rloop/e0029_census.py` (copy in `code/e0029_census.py`). It reuses the frozen HELMET parsers and the scorer.
- **Splice definition:**
  - The target marker is the first 8 characters of the gold value. It must be unique among the visible records.
  - The terminal suffix must be at least 8 characters long and unique to a different visible record.
  - Prompts are re-tokenized and checked against the stored hash.
- **Cap-hit check:** each wrong cap hit is re-scored at three boundaries: the first newline, the first sentence end and the first 32 tokens. The full-output scorer replay must match the stored score.
- **Fix round 1 (audit):** record matches are now deduplicated by record identity (key, value). A repeated-record regression case was added to the known-answer test.

## Commands (from the repository root)
```
/usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop job --exp E-0029 --gpus 0 --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps <hub/transformers wheels> && python3 -u tests/rloop/e0029_census.py --mode sanity --out /NAS/SJ/actquant/rloop/experiments/E-0029/results"
(same with --mode census)
python3 experiments/E-0029/code/make_figures.py experiments/E-0029/results
```
- **Jobs:** Slurm 1717715 (sanity, fix 1) and 1717738 (census, fix 1). Both returned rc 0 and used 0 GPUs; see `results/jobs.jsonl`.
- **Environment:** transformers 4.51.3 and huggingface_hub 0.30.2, installed from wheels.

## Results
Source: `results/census_summary.json`, `results/splice_rows.jsonl`, `results/cap_rows.jsonl` and `results/metrics.json`. This is one census, so seeds do not apply.

| Metric | Group | Predicted | Observed |
|---|---|---|---|
| verified_splice_count | draws | > 0 | **143** |
| verified_splice_count | knapsack | (baseline) | 0 |
| verified_early_correct_count | draws | > 0 | **0** |
| verified_early_correct_count | knapsack | (baseline) | 0 |

**Splices (json_kv failures, random draws).** Every row has `tokenization_verified` = true.

| Budget | Failures | Eligible | Ambiguous (excluded) | Marker found | Verified splice | Share of eligible | Round 0 |
|---|---|---|---|---|---|---|---|
| 5.155 | 1238 | 1228 | 10 | 837 | 95 | 7.7 % | 83 / 1202 |
| 5.762 | 364 | 358 | 6 | 276 | 48 | 13.4 % | 43 / 349 |
| knapsack 5.155 | 1 | 1 | 0 | 1 | 0 | 0 % | 0 / 1 |

The knapsack has no json_kv failures at 5.762.

**Early-correct cap hits.**
- **Eligible wrong cap hits:**
  - draws: 3,162 (5.155: json_kv 1238, hotpotqa 374, nq 296, triviaqa 217; 5.762: 364, 280, 298, 95)
  - knapsack: 16
- **Verified early-correct:** 0 at every boundary, task and budget.
- **Scorer replay:** it matched the stored score on all 3,178 eligible rows. In addition, 7 rows ended on a genuine stop token at the cap; they are reported separately as `stop_token_at_cap`.

**Scorer monotonicity.**
- The scorer is **not** monotone. In constructed probes, shortening the output turned a 0 into a 1 for every task scorer: substring exact match for json_kv and KILT, and exact match for banking77/clinic150.
- In an archive sweep of 3,178 rows (188,622 prefixes scored), 0 rows had a prefix that scored 1.

## Checks
- **Known-answer test:** passed (`results/sanity/sanity_result.json`):
  - 5/5 synthetic splices were detected, each with the correct foreign record.
  - The repeated-record regression case was detected (foreign record ctx:17, 2 copies).
  - 5/5 synthetic early-correct cap hits were detected.
  - 0/5 clean controls were flagged.
- **Engine precheck:** OK.

## Deviations
- The engine adopted the jobs.jsonl row of the round-0 sanity job with the default `gpus=1` (0.26 GPU-h). That job ran on the CPU partition and requested no GPU.
- **Fix round 1:**
  - Splice and marker matches are now deduplicated by record identity.
  - The round-0 outputs were moved to `results/round0_pre_fix/` for comparison.
  - The number of ambiguous rows fell from 51 to 16, and the number of verified splices rose from 126 to 143.

## Changed files outside the experiment
- `search/tests/rloop/e0029_census.py` (new; edited in fix round 1)

## Figures
- `results/figures/census.png` (listed in `results/figures.yaml`)
