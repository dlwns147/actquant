E-0021, the Qwen3-8B grid replay, met both preregistered numerical predictions in one deterministic CPU run. The saved historical rule reproduced 10 of 10 archived selections, and the hard-cap rule covered both primary budgets under the repository memory formula, compared with zero for the archived picks. The audit fails because the published figure omits the two lowest budgets while claiming full coverage and gives an incorrect account of how the calibration scores change. The figure can be corrected from the existing results without rerunning the replay. [OBS:experiment/results/selections.csv] [OBS:experiment/results/figures.yaml] [OBS:experiment/results/figures/grid_caps.png]

### Numerical and execution checks

I checked the locked preregistration, matched the recorded input and runner hashes, and compared the replay with the saved picker. Both paths use the same ordered grid, stored calibration score \(J\), inclusive historical window, repository memory calculation, and first-minimum tie rule. The hard-cap rule changes eligibility on that same grid. The replay reads stored scores and does not access benchmark items, train a model, or load a checkpoint. [OBS:experiment/prereg.lock] [OBS:experiment/code/grid_cap_replay.py] [OBS:experiment/results/grid_cap_manifest.json]

I independently sorted the 520 emitted grid rows by memory, checked the eligibility boundary at each primary cap, and checked the lowest score among eligible rows. Slack is the cap minus the repository memory estimate. [OBS:experiment/results/grid_rows.json] [OBS:experiment/results/selections.csv]

| Cap (GiB) | Eligible rows of 520 | Hard-cap pick and slack | Archived pick and slack |
|---|---:|---|---|
| 5.155 | 163 | Row 344, +1,812,766 bytes | Row 314, −26,498,786 bytes |
| 5.762 | 357 | Row 89, +11,171,141 bytes | Row 350, −25,903,195 bytes |

The selection table, metrics file, and original Slurm log agree on 10 historical identity matches and a gain of two feasible primary budgets. The recorded known-answer fixture returned 10,001 bytes for the historical rule and 9,999 bytes for the hard-cap rule at a 10,000-byte cap. The tie, exact-cap, and empty-set fixtures also passed. At 5.155 GiB, the replacement exceeds the cap by 308,194 bytes under the rotary-cache recount and by 6,053,858 bytes under the packed-word recount, so its eligibility depends on the accounting convention. [OBS:experiment/results/selections.csv] [OBS:experiment/results/metrics.json] [OBS:experiment/results/grid_cap_manifest.json] [OBS:experiment/results/jobs.jsonl]

```verdict
pass: false
redesign: false
redesign_reason: ""
blocking:
  - "The figure script clips the memory axis at 4.8 GiB (experiment/code/fig_grid_caps.py:14), hiding both sets of selections at 4.548 and 4.750 GiB while experiment/results/figures.yaml:3 claims to show the entire grid and all selections. The reading guide on line 4 also implies a uniform score penalty, but the hard-cap score is lower at 4.548 GiB (0.138671875 versus 0.139434814453125) and 6.165 GiB (0.009695053100585938 versus 0.0097198486328125). The figure misstates the coverage and direction of the score trade-off. Regenerate it from the existing results with the full memory range and show signed slack or explicit cap markers for each selection. Describe the score differences as budget-dependent."
nonblocking:
  - "The adopted record for Slurm job 1714686 in experiment/results/jobs.jsonl:1 lists one GPU and 0.285337 GPU-hours, while the submitted job used the CPU partition with zero GPUs. The named log is absent from the audit snapshot, but its original copy in the experiment results directory was available for inspection and contains the matching command, fixture outcomes, and metrics. Correct the accounting record and include the existing log in the audit snapshot."
  - "The verification at experiment/code/grid_cap_replay.py:149–155 checks hashes, scores, memory values, and hard-cap eligibility against the same in-memory rows used to select the picks. The stronger wording in experiment/exec_report.md implies that all 22 selections were independently re-derived. Describe the check as an internal consistency check. The primary hard-cap minima were independently checked against the emitted rows during this audit."
  - "The hashes in experiment/results/grid_cap_manifest.json match the available inputs and runner. The host provenance in experiment/results/provenance_host.txt does not establish a version-controlled November picker revision. Attribute the reproduction to the available hashed inputs and picker."
prereg_deviations:
  - "The foreground submission wrapper timed out during cleanup, after result generation. The cluster job completed and was adopted after 1,027.21 seconds, within the 30-minute CPU limit."
  - "The preregistration calls for input-schema and integrity validation before selection. The runner checks row count, finite scores, and matching labels at experiment/code/grid_cap_replay.py:86–98, but does not explicitly validate architecture shape or stop on a false integrity flag. The observed checks passed and the archived identities matched, so the missing guards did not change the reported counts."
  - "The reported edits outside the experiment directory were the runner requested by the preregistration and a one-line project pointer. The one-budget smoke test used the preregistered foreground command."
```