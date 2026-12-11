**Pass.** E-0021 (the Qwen3-8B grid-selection replay) supports C-0073 (the archived grid selections exceed their nominal memory caps). One deterministic enumeration reproduced all 10 archived architectures, stored calibration scores, and historical candidate counts. All 10 archived selections exceeded their caps under the repository’s memory formula. Applying the hard cap to the same 520 rows supplied eligible replacements at both primary budgets, a gain of 2 feasible targets over the archived baseline that clears the preregistered threshold of 1.5. [OBS:experiment/prereg.md] [OBS:experiment/results/selections.csv] [OBS:experiment/results/metrics.json]

### Decision checks

Signed slack is the integer byte cap minus the selected architecture’s repository memory estimate. The two primary comparisons can be checked directly from the selection table. Each comes from the same enumeration, with zero random seeds. [OBS:experiment/results/selections.csv]

| Cap (GiB) | Cap (bytes) | Archived row | Archived slack (bytes) | Hard-cap row | Hard-cap slack (bytes) |
|---|---:|---:|---:|---:|---:|
| 5.155 | 5,535,139,102 | 314 | −26,498,786 | 344 | +1,812,766 |
| 5.762 | 6,186,900,389 | 350 | −25,903,195 | 89 | +11,171,141 |

The accounting convention matters at **5.155 GiB**. Row 344 exceeds that cap by 308,194 bytes under the rotary-cache recount and by 6,053,858 bytes under the packed-word recount. At **5.762 GiB**, row 89 fits under every recorded convention, with 973,733 bytes remaining under the tightest recount. Both archived primary selections exceed their caps under every recorded convention. [OBS:experiment/results/selections.csv]

Both rules use the same ordered candidate rows, stored calibration score \(J\), and first-minimum tie rule. The historical filter admits memory from the nominal budget through 100.5% of that budget. The replacement filter admits memory at or below the exact integer byte cap. The replay uses stored scores and architecture data throughout, with no training, checkpoint selection, or benchmark outcomes entering either choice. [OBS:experiment/code/grid_cap_replay.py] [OBS:/login2-data/leesangjun/SJ/actquant/search/tests/analysis/rashomon_select.py]

The original log for Slurm job 1714686 confirms that the known-answer tests ran. At a 10,000-byte cap, the historical rule selected 10,001 bytes and the hard-cap rule selected 9,999 bytes, exactly as preregistered. The tie, exact-cap, and empty-set fixtures also passed. The same log records 10 historical matches and feasible-target counts of 2 and 0, agreeing with the saved metrics. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0021/results/jobs/20261204-031504_9bdde3_cpu_job.log] [OBS:experiment/results/metrics.json]

### Figure and scope

The earlier blocking figure issue is resolved. The rendered figure includes the selections at 4.548 and 4.750 GiB, and its signed-slack panel distinguishes over-budget selections from feasible ones. The score panel agrees with the selection table at all ten shared labels. Hard-cap \(J\) is lower at 4.548 GiB (0.138672 versus 0.139435) and at 6.165 GiB (0.009695 versus 0.009720), and higher at the other eight. The plotting script reads the saved grid rows and selections directly. [OBS:experiment/results/figures/grid_caps.png] [OBS:experiment/code/fig_grid_caps.py] [OBS:experiment/results/figures.yaml] [OBS:experiment/results/selections.csv]

The executor disclosed two external changes, the replay runner under `search/tests/rloop/` and a result pointer in `search/PROJECT.md`. The supplied provenance identifies the replay inputs by hash but provides no complete before-and-after inventory of the external working tree. [OBS:experiment/exec_report.md] [OBS:experiment/results/provenance_host.txt]

```verdict
pass: true
redesign: false
redesign_reason: ""
blocking: []
nonblocking:
  - "The adopted record at experiment/results/jobs.jsonl:1 charges one GPU and 0.285337 GPU-hours. The submission specified zero GPUs on the CPU partition. Correct the accounting and include the existing source job log in the audit snapshot. The source log confirms the fixtures and both primary counts. [OBS:experiment/results/jobs.jsonl] [OBS:experiment/exec_report.md] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0021/results/jobs/20261204-031504_9bdde3_cpu_job.log]"
  - "The one-budget smoke test has saved output and no separate scheduler record. Its matching 5.155 GiB selections are also present in the recorded full run. Identify the smoke output as a foreground check in the run inventory. [OBS:experiment/exec_report.md] [OBS:experiment/results/one_item_stdout.txt] [OBS:experiment/results/selections.csv]"
  - "The report at experiment/exec_report.md:35 describes all 22 picks as re-derived. Lines 149–155 of the runner check the recorded row's hash, score, memory, and hard-cap eligibility against the same in-memory row. Describe this as an internal consistency check. [OBS:experiment/code/grid_cap_replay.py]"
  - "The host provenance does not establish the November picker and memory-formula revision. Attribute the ten reproduced identities to the hashed replay inputs and source files. [OBS:experiment/results/provenance_host.txt] [OBS:experiment/results/grid_cap_manifest.json]"
prereg_deviations:
  - "The foreground submission wrapper timed out during cleanup, and the engine adopted the completed job. The recorded duration was 1,027.21 seconds, within the preregistered 30-minute limit. [OBS:experiment/exec_report.md] [OBS:experiment/results/jobs.jsonl]"
  - "The preregistration calls for schema and integrity validation before selection. Lines 86–98 of the runner record row count, score finiteness, and label agreement without stopping on a false integrity flag or explicitly checking architecture shapes. The recorded checks passed on this input, which contained 520 unique architectures and reproduced all ten archived selections. [OBS:experiment/prereg.md] [OBS:experiment/code/grid_cap_replay.py] [OBS:experiment/results/grid_cap_manifest.json]"
```