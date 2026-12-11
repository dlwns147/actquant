# E-0030 exec report (status: done)

E-0030 (profile-rarity census) ran on SLURM CPU. Under uniform placement in each 0.05 GiB band, 4,096 accepted placements per cap were compared with the count profiles of the corrected-grid and s0le references. In every case 0 of 4,096 placements had a profile as rare as the reference (rarity percentile 0.0, Wilson 95% upper bound 0.00094). The known-answer test and byte/band checks passed.

Question: how often is a sampled allocation's count profile at least as rare (multinomial multiplicity <=) as each reference profile?

Code (outside experiment dir): `/login2-data/leesangjun/SJ/actquant/search/tests/rloop/t13_profile_diagnostic.py` (reuses `components`, `memory`, `arch_key` from `e0013_frame.py`, `BandFrame` from `e0013b_frame.py`).

Commands (job command, SLURM CPU, run from repo root of search):
- smoke: `cpu_job.sh "python3 -u tests/rloop/t13_profile_diagnostic.py --cap 5.762 --smoke --out results/smoke.json"`
- full: `cpu_job.sh "python3 -u tests/rloop/t13_profile_diagnostic.py --full --out-dir results"` (PCG64 seeds 8605155 for 5.155 GiB, 8605762 for 5.762 GiB; 1 seed-stream per cap)
Raw outputs: `results/census.json`, `results/smoke.json`, `results/metrics.json`, `results/per_unit.jsonl`, logs in `results/jobs/`.

## Results (from results/census.json; all 4,096 accepted draws per cap, with replacement)
| Cap (GiB) | Reference | log10 multiplicity | Slack (bytes) | Rarity percentile | Wilson 95% CI | Predicted |
|---|---|---|---|---|---|---|
| 5.762 (primary) | corrected grid | 95.43 | 11,171,141 | 0.0 (0/4096) | [0, 0.00094] | < 0.10 |
| 5.762 (primary) | s0le | 98.34 | 4,386,629 | 0.0 (0/4096) | [0, 0.00094] | < 0.10 |
| 5.155 | corrected grid | 106.41 | 1,812,766 | 0.0 | [0, 0.00094] | (secondary) |
| 5.155 | s0le | 111.98 | 4,608,382 | 0.0 | [0, 0.00094] | (secondary) |

Sampled-placement log10 multiplicity quantiles (1/10/50/90%): 5.762: 162.6/165.0/167.3/169.4; 5.155: 173.1/175.3/177.5/179.5. 
Archived uniform draws (20 per cap): percentiles range 0.078–0.757 at 5.155 GiB and 0.054–0.954 at 5.762 GiB; 2 of 20 are below 0.10 at each cap (5.155: 0.0779, 0.0913; 5.762: 0.0542, 0.0886). Full list in census.json `archived_draws`.
Sampler: 5.155: 4096 accepted / 5348 proposed (1249 above band, 3 below); 5.762: 4096 / 4480 (0 above, 384 below). 0 byte mismatches or out-of-band samples. Input SHA-256s are in census.json.

## Deviations
None from the prereg. The first one-item prerun (rc 2) failed only because the script did not exist yet. Job 1718747 was a duplicate smoke submission (harmless). Job names in jobs.jsonl label 1718787/1718788 swapped relative to the commands above; both exit 0. No figures produced (optional).
