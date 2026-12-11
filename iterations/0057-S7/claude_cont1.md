I replayed the archived Qwen3-8B grid selections on CPU from stored files only. The saved selection rule gave back all 10 archived picks exactly: the same architecture, stored score and band count. None of those picks fits its memory cap. A second rule, which takes the lowest-score grid row with memory ≤ cap, finds a fitting row at all 12 caps, including both primary caps (5.155 and 5.762 GiB).

- **Checks:** the known-answer tests, the input checks and the re-check of all 22 picks against the source rows passed. The engine's file precheck also passed.
- **Job record:** Slurm job 1714686 finished with exit code 0, and the engine has now logged it in `results/jobs.jsonl`. That entry shows 1 GPU and 0.285 GPU-hours because it used the default GPU count. The job actually ran on the CPU partition, so real GPU use was 0. The 1,027 seconds of wall time include about 16 minutes of container cleanup after the run finished.
- **Code version:** the selection script has no git history, so the November code version is identified only by current file hashes.

I updated `experiments/E-0021/exec_report.md` with the job-record note and the `search/PROJECT.md` change. The other outputs are in `experiments/E-0021/results/`.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0021/results
sanity_test_passed: true
infeasible: false
deviations: ["The first call's foreground job-command wrapper (sbatch --wait) was killed by the 10-min tool timeout during container cleanup of Slurm job 1714686; the engine later adopted the job (jobs.jsonl row: rc 0, 1027 s). That row records gpus 1 / gpu_h 0.285 by default, but the job ran on the CPU partition with --gpus 0 (actual GPU use 0).", "One-item check ran on the login node, as the prereg's one-item command specifies.", "Git provenance: picker script untracked, utils/func.py modified, config/qwen3.json untracked; the revision is identified only by current SHA-256 hashes (manifest + results/provenance_host.txt).", "Per the PI directives, added a one-line pointer to search/PROJECT.md."]
changed_files_outside_experiment: ["/login2-data/leesangjun/SJ/actquant/search/tests/rloop/grid_cap_replay.py (new)", "/login2-data/leesangjun/SJ/actquant/search/PROJECT.md (one-line pointer appended before anchor)"]
summary: "Historical grid rule reproduces 10/10 archived Qwen3-8B grid identities (scores and band counts too); 0/2 archived primary-cap picks fit memory<=cap, while the hard-cap rule finds eligible grid rows at all 12 caps (2/2 primary); 6 hard-cap picks become infeasible under at least one E-0010 recount convention."
```

~~~brief
**What changed.** E-0021 (replay of the grid comparator) ran. The saved selection rule reproduces all 10 archived Qwen3-8B grid choices. All 10 of those choices exceed their memory budget. A grid configuration that fits under the cap exists at every budget, including 5.155 and 5.762 GiB.

**What was run.** One deterministic pass on a CPU over the 520 stored grid configurations, using stored scores only and no GPU. It compares two selection rules. The historical rule picks the lowest calibration score among configurations whose memory falls between the budget and 0.5% above it. The hard-cap rule picks the lowest score among configurations whose memory is at or below the budget. The historical rule ran at the 10 historical budget labels. The hard-cap rule ran at 12 caps: the 10 charter caps plus the historical labels 5.559 and 6.165. Each pick's memory was also recounted with three byte-count conventions from E-0010 (the earlier memory recount).

**Result.** Archived configurations reproduced: 10 of 10 (predicted above 9.5). The calibration score and the number of configurations inside the box also match the archive at all 10 labels. Primary caps served by a configuration that fits: 2 of 2 under the hard-cap rule versus 0 of 2 for the archived picks (predicted gain above 1.5). At 5.155 GiB the archived pick is 26,498,786 bytes over the cap. The hard-cap pick there is row 344, 1,812,766 bytes under the cap, with score 0.044205 versus 0.042030 for the archived pick. At 5.762 GiB the archived pick is 25,903,195 bytes over. The hard-cap pick is row 89, 11,171,141 bytes under, with score 0.017532 versus 0.017105. There is one deterministic enumeration and no random seeds.

**Checks.** All known-answer tests passed: a 10,000-byte cap example, a score tie, an exact-cap winner and an empty feasible set. The input checks passed: 520 rows, finite scores and matching budget labels. All 22 picks re-derived correctly from the source rows, and the engine's file precheck passed. Deviation: the job wrapper was cut off by a tool timeout during cleanup. The cluster job finished successfully and was recorded later. Its compute record shows 0.285 GPU-hours by default, but the job ran on a CPU-only partition, so real GPU use was 0.

**Caveats.** The hard-cap picks at 4.953, 5.155, 5.357, 5.964, 6.165 and 6.166 GiB stop fitting the cap under at least one of the three alternative byte counts. At 5.155 GiB the alternative that keeps the rotary-embedding cache is over by 308,194 bytes. Which memory convention is correct changes eligibility. The selection script has no git history, so the historical code version is identified only by current file hashes.
~~~