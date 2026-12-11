I replayed the archived Qwen3-8B grid selections on CPU. All 10 archived picks came back exactly: the same architecture, stored score and band count. None of them fits its memory cap. Picking the lowest-score grid row that does fit (memory ≤ cap) finds one at all 12 caps, including 5.155 and 5.762 GiB.

- **Checks:** the known-answer fixtures, the input checks and the final check of every pick against the source rows all passed.
- **Job wrapper:** the job command was killed by my 10-minute tool timeout. The Slurm job (1714686) had already finished and written every output at 03:15. It is now stuck in the container cleanup step, so `jobs.jsonl` may be missing its compute record.
- **Revision provenance:** the picker script is not tracked by git, `utils/func.py` has uncommitted changes and `config/qwen3.json` is untracked. The November revision is therefore identified only by the current file hashes.
- **Extra edit:** as the standing directives require, I added a one-line pointer to `search/PROJECT.md`. That file is outside the experiment folder.

Files are in `experiments/E-0021/`:
- `exec_report.md`
- `results/grid_cap_manifest.json`
- `results/selections.csv`
- `results/metrics.json`
- `results/figures/grid_caps.png`

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0021/results
sanity_test_passed: true
infeasible: false
deviations: ["Foreground job-command wrapper (sbatch --wait) was killed by the 10-min tool timeout while Slurm job 1714686 was in container cleanup; the Python run had completed with all outputs, but results/jobs.jsonl may lack the measured-compute row (results/jobs/submitted.jsonl has the job id). CPU only.", "One-item check ran on the login node, as the prereg's one-item command specifies.", "Git provenance: picker script untracked, utils/func.py modified, config/qwen3.json untracked; the revision is identified only by current SHA-256 hashes (manifest + results/provenance_host.txt).", "Per the PI directives, added a one-line pointer to search/PROJECT.md."]
changed_files_outside_experiment: ["/login2-data/leesangjun/SJ/actquant/search/tests/rloop/grid_cap_replay.py (new)", "/login2-data/leesangjun/SJ/actquant/search/PROJECT.md (one-line pointer appended before anchor)"]
summary: "Historical grid rule reproduces 10/10 archived Qwen3-8B grid identities (scores and band counts too); 0/2 archived primary-cap picks fit memory<=cap, while the hard-cap rule finds eligible grid rows at all 12 caps (2/2 primary); 6 hard-cap picks become infeasible under at least one E-0010 recount convention."
```

~~~brief
**What changed.** E-0021 (replay of the grid comparator) ran. The saved selection rule reproduces all 10 archived Qwen3-8B grid choices. All 10 of those choices exceed their memory budget. A grid configuration that fits under the cap exists at every budget, including 5.155 and 5.762 GiB.

**What was run.** One deterministic pass on a CPU over the 520 stored grid configurations, using stored scores only and no GPU. It compares two selection rules. The historical rule picks the lowest calibration score among configurations whose memory falls between the budget and 0.5% above it. The hard-cap rule picks the lowest score among configurations whose memory is at or below the budget. The historical rule ran at the 10 historical budget labels. The hard-cap rule ran at 12 caps: the 10 charter caps plus the historical labels 5.559 and 6.165. Each pick's memory was also recounted with three independent byte-count conventions from E-0010 (the earlier memory recount).

**Result.** Archived configurations reproduced: 10 of 10 (predicted above 9.5). The calibration score and the number of configurations inside the box also match the archive at all 10 labels. Primary caps served by a configuration that fits: 2 of 2 under the hard-cap rule versus 0 of 2 for the archived picks (predicted gain above 1.5). At 5.155 GiB the archived pick is 26,498,786 bytes over the cap. The hard-cap pick there is row 344, 1,812,766 bytes under the cap, with score 0.044205 versus 0.042030 for the archived pick. At 5.762 GiB the archived pick is 25,903,195 bytes over. The hard-cap pick is row 89, 11,171,141 bytes under, with score 0.017532 versus 0.017105. There is one deterministic enumeration and no random seeds.

**Checks.** All known-answer tests passed: the 10,000-byte cap example, a score tie, an exact-cap winner and an empty feasible set. The input checks passed: 520 rows, finite scores and matching budget labels. All 22 picks re-derived correctly from the source rows. Deviation: the job wrapper was cut off by a tool timeout while the cluster job was in its cleanup step. The run itself had finished, but its measured-compute record may be missing.

**Caveats.** The hard-cap picks at 4.953, 5.155, 5.357, 5.964, 6.165 and 6.166 GiB stop fitting the cap under at least one of the three alternative byte counts. At 5.155 GiB the alternative that keeps the rotary-embedding cache is over by 308,194 bytes. Which memory convention is correct changes eligibility. The selection script has no git history, so the historical code revision is identified only by current file hashes.
~~~