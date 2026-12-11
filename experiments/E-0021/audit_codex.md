The re-audit passes for E-0021, the Qwen3-8B grid replay. The revised figure shows the previously clipped selections at 4.548 and 4.750 GiB, displays signed memory slack, and correctly shows that the stored calibration score can rise or fall depending on the budget. In one deterministic CPU run, the historical rule reproduced 10 of 10 archived selections, and the hard-cap rule covered both primary budgets under the repository’s memory formula, compared with zero for the archived picks. Both preregistered predictions were met. [OBS:experiment/results/figures/grid_caps.png] [OBS:experiment/results/selections.csv] [OBS:experiment/results/metrics.json]

### Re-audit checks

I inspected the regenerated image and its plotting script against the saved selection table without executing the experiment or plotting code. The hard-cap pick’s stored calibration score is lower by approximately 0.000763 at 4.548 GiB and 0.0000248 at 6.165 GiB. It is higher at the other eight shared budgets. The signed-slack panel shows that all ten historical picks exceed their nominal caps and all twelve hard-cap selections fit under the repository’s memory formula. [OBS:experiment/code/fig_grid_caps.py] [OBS:experiment/results/figures.yaml] [OBS:experiment/results/selections.csv]

At 5.155 GiB, subtracting the selected architecture’s estimated memory from the cap gives 1,812,766 bytes of slack, while the archived pick exceeds the cap by 26,498,786 bytes. At 5.762 GiB, the corresponding values are 11,171,141 bytes of slack and a 25,903,195-byte overage. The 5.155 GiB replacement exceeds the cap by 308,194 bytes under the rotary-cache recount and by 6,053,858 bytes under the packed-word recount. Its feasibility therefore depends on the accounting convention. [OBS:experiment/results/selections.csv]

The original Slurm log for job 1714686 records the replay command, passing known-answer tests, and the same metric counts as the saved results. The known-answer test chose 10,001 bytes under the historical rule and 9,999 bytes under the hard-cap rule for a 10,000-byte cap. The score-tie, exact-cap, and empty-set tests also passed. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0021/results/jobs/20261204-031504_9bdde3_cpu_job.log] [OBS:experiment/results/jobs.jsonl]

```verdict
pass: true
redesign: false
redesign_reason: ""
blocking: []
nonblocking:
  - "The adopted record at experiment/results/jobs.jsonl:1 lists one GPU and 0.285337 GPU-hours for Slurm job 1714686. The submitted script used the CPU partition with zero GPUs. The original job log was available at the experiment's source location, while the audit snapshot omitted it. Correct the accounting record and include the existing log in the snapshot."
  - "The report at experiment/exec_report.md:35 says all 22 selections were re-derived. The check at experiment/code/grid_cap_replay.py:149–155 validates recorded hashes, scores, memory values, and hard-cap eligibility against the same in-memory rows used for selection. Describe it as an internal consistency check."
  - "The hashes in experiment/results/grid_cap_manifest.json identify the inputs and picker used for the replay. The host provenance at experiment/results/provenance_host.txt does not establish the November code revision. Attribute the reproduction to the hashed inputs and picker."
  - "The generated summary at experiment/poc.md:3 and :23 still says the experiment has yet to run and lists no result figure. Refresh it from the completed run and the revised figure metadata."
prereg_deviations:
  - "The foreground submission wrapper timed out during container cleanup after the replay wrote its results. The completed job was adopted after 1,027.21 seconds, within the preregistered 30-minute CPU limit."
  - "The preregistration calls for input-schema and integrity validation before selection. The runner at experiment/code/grid_cap_replay.py:86–98 checks row count, score finiteness, and matching labels, but has no explicit architecture-shape validation or abort on a false integrity flag. The recorded integrity checks passed and all ten archived identities matched."
```