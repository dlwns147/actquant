E-0040, the fixed-stream replay of batch gain at deployment memory caps, passes audit for its preregistered inconclusive outcome. I checked the replay code, Slurm logs, raw hit records, decision metrics, and both figures. Joint cap gain missed two of the three informative targets and tied the fastest comparator on the third. The fourth target was already in Llama’s starting archive, so the preregistration leaves C-0139, the claim that joint cap gain saves evaluations at both deployment caps on both traces, hypothesized. [OBS:experiment/prereg.md] [OBS:experiment/results/summary.json] [OBS:experiment/results/hits_llama-moo4.csv] [OBS:experiment/results/hits_qwen-genome.csv]

### Timing and comparator fairness

The replay used one archived seed-0 trajectory per model, with 199 logged rounds for Llama-3.1-8B-Instruct and 200 for Qwen3-8B. Every decision comparator received the same proposals, prior scores, and allowance of up to 25 complete evaluations per round. The code computes each forecast from prior rows only and reveals current scores after selection. The realized-score oracle is a separate reference for the earliest possible hit. [OBS:experiment/prereg.md] [OBS:experiment/code/deployment_cap_gain_replay.py:309]

I recomputed first-hit evaluation counts from the raw hit records and checked them against the decision metrics. [OBS:experiment/results/hits_llama-moo4.csv] [OBS:experiment/results/hits_qwen-genome.csv] [OBS:experiment/results/metrics.json]

| Model and memory cap | Joint cap gain | Fastest comparator |
|---|---:|---|
| Llama, 5.155 GiB | Miss through 4,975 evaluations | Score rank and cap proximity, 3,150 evaluations |
| Llama, 5.762 GiB | Target already present in the 520 starting rows | Cell excluded by the preregistered rule |
| Qwen, 5.155 GiB | Miss through 5,000 evaluations | Cap proximity and archive order, 4,925 evaluations |
| Qwen, 5.762 GiB | 4,425 evaluations | All five decision comparators, 4,425 evaluations |

In all three informative cells, at least one comparator hit in the first round when the target was available. A change limited to the hypervolume or score-rank comparator therefore cannot create an evaluation lead for joint cap gain. The holdout here is temporal within each fixed archive. The measurements address shortlist recovery on those archives, and a live search with policy-dependent proposals would answer a different question. [OBS:experiment/results/summary.json] [INFER]

### Sanity, provenance, and figures

The earlier serialization crash was fixed. The next smoke job logged the expected greedy picks, a gain of 1.6, and matching hypervolume values of 16.325. It still failed the weight-bit accounting check. The subsequent full CPU replay repeated the known-answer tests, passed the weight-bit check for both archives, and finished with all checks passing. I located the matching Slurm records and logs for both jobs in the source experiment directory. [OBS:experiment/audit_feedback.md] [OBS:experiment/results/smoke_qwen-genome_round1/summary.json] [OBS:experiment/results/jobs.jsonl] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0040/results/jobs/20261204-165301_094172_cpu_job.log]

The timing plot agrees with the hit records and labels the seed-set panel as uninformative. Summing the raw per-round gains gives 74.26% and 68.06% of full-batch gain for joint cap gain on Llama and Qwen, respectively, matching the report’s rounding. The heatmap rounds two Llama entries at 4.548 GiB from 99.78% to 100%. Its legend should say that labels are rounded and that exact 100% means all available improvement was recovered. The two reported external file changes were the replay script and the project-log entry, both of which I located. The audit snapshot has no Git metadata for an independent inventory of workspace changes. [OBS:experiment/code/make_outputs.py:57] [OBS:experiment/results/figures.yaml] [OBS:experiment/results/hits_llama-moo4.csv] [OBS:experiment/results/hits_qwen-genome.csv] [OBS:experiment/exec_report.md:101]

```verdict
pass: true
redesign: false
redesign_reason: ""
blocking: []
nonblocking:
  - "The Qwen smoke run exited successfully but failed the weight-bit accounting check in results/smoke_qwen-genome_round1/summary.json. The full run passed that check and repeated the known-answer tests. The execution report should distinguish the two runs."
  - "The first one-item submission used 0.036667 recorded GPU-hours against a zero-GPU-hour preregistration and stopped before running the replay script. Both jobs that produced replay artifacts ran on CPUs."
  - "The gain-recovery heatmap rounds 99.78% to 100% for joint cap gain and singleton cap-gain rank at the Llama 4.548 GiB cap. The legend should distinguish rounded labels from exact full recovery and refer to rounds with available improvement. The stored gains and primary timing are unaffected."
  - "The source Slurm logs substantiate the measured runs, but the audit snapshot contains the job records without their corresponding logs. Including the logs would make the snapshot self-contained."
prereg_deviations:
  - "The hypervolume port uses zero improvement threshold in experiment/code/deployment_cap_gain_replay.py:131, while the reference applies a positive threshold in some modes. Equal-length filling also lets it select zero-gain rows. Other registered rivals already hit at the earliest possible round in every informative primary cell."
  - "The score-rank implementation in experiment/code/deployment_cap_gain_replay.py:152 places candidates that fit any cap before candidates that fit none. Other registered rivals already establish the earliest possible hit in every informative primary cell."
  - "The implementation reads the archives' unlisted seed-statistics files to check the 520-row boundary. It also reads the deployment CSV's allocation and memory columns for a validation check. Only the budget column supplies the replay caps."
  - "The first engine one-item submission requested a GPU and failed because the script had not yet been installed. The subsequent smoke and full replay jobs used CPUs."
  - "The preregistration calls for omitting win and kill indicators when a primary cell is uninformative. The exporter writes zeros with decision_withheld set to 1 to satisfy the engine's required metric fields. Those zeros are placeholders and the registered claim remains hypothesized."
```