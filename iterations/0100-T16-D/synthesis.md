E-0031 (half-batch compression-search replay) stopped at admission before launching a job. I verified the archive boundaries and reproduced the stored calibration minima at all ten memory caps, but the archive has only two productive late rounds at 5.155 gibibytes (GiB) and one at 5.762 GiB. The original design required five at each cap. The replacement tests a narrower question: whether allocation coverage recovers more calibration gain across the ten caps, both overall and in late rounds. [OBS:experiment/audit.json] [OBS:experiment/prereg.md] [OBS:save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats] [OBS:save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_history.json] [INFER]

## Analysis

C-0114 (multi-budget compression-search efficiency) asks whether fewer complete evaluations can recover the gains of the current search. C-0120 (feasible allocation coverage improves batch yield) required a robust advantage at both target caps. A round is productive at a cap when at least one of its 50 proposals improves the best feasible calibration score entering that round. I reconstructed the following counts from one Qwen3-8B trajectory using the stored caps and the checkout’s memory accounting at 16,384 tokens. [OBS:knowledge/claims.jsonl] [OBS:save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats] [OBS:utils/func.py]

| Slice | Productive rounds | Share of available gain from the largest round |
|---|---:|---:|
| All ten caps, rounds 1–200 | 38 of 200 | 20.5% |
| All ten caps, rounds 100–200 | 12 of 101 | 20.6% |
| 5.155 GiB, rounds 100–200 | 2 of 101 | 80.1% |
| 5.762 GiB, rounds 100–200 | 1 of 101 | 100% |

At 5.155 GiB, the first 25 archived proposals capture the entire gain from the larger late round. Deleting the smaller round therefore leaves zero possible advantage over that rival. At 5.762 GiB, deleting the sole productive late round leaves zero available gain. Fixing admission alone cannot make the original comparison decisive. The nearby `jsdlog` archive uses different seed and cache source pools and contributes only one and two productive late rounds at the respective caps. [OBS:save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats] [OBS:save/awq_table/bo3/Qwen3-8B_eps_moo4_jsdlog/iter_200.stats] [INFER]

Across all caps, a hindsight policy can recover 100% of the full-batch gain by including at most ten cap-specific winners among its 25 choices. Against the stronger of archived-prefix and exact uniform selection, that leaves at most 48.6 percentage points of headroom overall and 50.0 points in rounds 100–200 before whole-round deletions. The historical score predictor may reduce that headroom. The replacement keeps it as a rival because prior scores could explain the gain attributed to coverage. The closest project precedent is G-0093 (four-axis surrogate proposal generation), which produced this trace. The replay changes which intact proposals receive complete evaluations. [OBS:save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats] [OBS:knowledge/graveyard.jsonl] [INFER]

The admission checker resolves relative input paths from the experiment engine’s project root. The replacement uses verified absolute runtime paths. The current automatic smoke-test hook runs before the executor can create a new runner and inherits the default one-GPU allocation. The preregistration therefore specifies an executor-run smoke test with an explicit zero-GPU request. I checked the paths and engine code. The new runner and its container smoke test are pending. [OBS:experiment/exec_report.md] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/rloop/expqueue.py] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/rloop/loop.py] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/rloop.json] [INFER]

## Open questions

- **Does coverage beat the strongest equal-count policy on the logged proposals?** The pooled replay can answer this in one central processing unit (CPU) job. It will also show whether archived order, memory coverage, or the historical score predictor is the strongest rival. [INFER]
- **Would the gain persist at both target caps in a live search?** The fixed replay supplies every policy with the same full archived history. A positive result would justify an independently seeded, equal-evaluation trial that feeds each search only its own measured scores. [INFER]

## Ranked shortlist

1. **Pooled half-batch replay.** Test whether coverage clears the existing 10-percentage-point practical margin overall and in late rounds across all ten caps. [INFER]
2. **Independent live search.** Design this only if the pooled replay clears both margins. It would test the effect of reduced feedback on later proposals and provide new evidence at the two target caps. [INFER]

## Knowledge updates

C-0120 remains hypothesized under its original rule. C-0126 (pooled allocation coverage improves gain recovery) records the narrower finite-trace hypothesis for the replacement ticket. [OBS:knowledge/claims.jsonl] [INFER]

```claims-jsonl
{"op":"add","id":"C-0126","kind":"hypothesis","title":"Pooled allocation coverage improves gain recovery","statement":"On the logged Qwen3-8B joint compression search, evaluating 25 of each 50 proposals selected by cap-feasible allocation coverage recovers at least 10 percentage points more available calibration gain than the strongest equal-count rival across ten memory caps, both overall and in rounds 100–200, including after any single-round deletion.","status":"hypothesized","evidence":[],"parents":["C-0114","C-0120"],"predictions":["The minimum coverage advantage over archived order, exact uniform selection, memory-only coverage and a historical nearest-neighbor score predictor is at least 10 percentage points in both the overall and late pooled slices, including after any single-round deletion."],"falsified_by":"On a valid replay of the logged Qwen3-8B search, the maximum pooled overall recovery advantage of allocation coverage over the strongest equal-count rival is at most zero percentage points across the full slice and all single-round deletions.","if_true":"Researchers running batched joint compression search would have grounds to test cap-feasible allocation coverage in a live equal-evaluation trial with independently seeded trajectories.","source":"A"}
```

```concept
flowchart LR
  H[Prior archive scores] --> S["Choose 25 proposals (changed)"]
  P[50 proposals and hard caps] --> S
  S --> G[Recovered calibration gain]
  P --> F[Full-batch available gain]
  F --> G
  G --> C[Compare equal-count policies]
```

~~~prereg
# Preregistration — Pooled recovery from half-batch compression search

**In plain words.** Each policy chooses 25 of the same 50 logged compression proposals before seeing their scores. Advance allocation coverage if it recovers materially more calibration gain than the simpler policies across all ten memory caps, including in late rounds.

- Type: discriminative
- Target claims: C-0126 (pooled allocation coverage improves gain recovery).
- Code change: new
- Depends on: none
- Size: One independent search trajectory, with 520 seed evaluations and 200 batches of 50 proposals. The pooled overall and late slices contain 38 and 12 productive rounds, respectively. The largest round supplies 20.5% and 20.6% of the available gain in those slices. Exact integration of the uniform rival removes simulation noise. Deleting one whole round measures sensitivity against the 10-percentage-point win margin and zero-point kill threshold. Between-search variation is unknown.
- Inputs: `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats`, `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_history.json`, `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv`, `/login2-data/leesangjun/SJ/actquant/search/config/qwen3.json`, `/login2-data/leesangjun/SJ/actquant/search/utils/__init__.py`, `/login2-data/leesangjun/SJ/actquant/search/utils/func.py`, `/login2-data/leesangjun/sbatch/actquant/cpu_job.sh`
- Start from: Use `tests/analysis/pick_convergence.py` as the implementation reference for round boundaries and hard caps. Build `tests/rloop/pooled_feasible_cover_replay.py` and import `compute_memory` from `utils.func`.
- One-item command: none
- Expected fields: Round index, cap in GiB, entering score, full-batch best score, policy, selected row IDs for deterministic policies, evaluation count, recovered gain and sanity status.
- Question: Does allocation coverage recover at least 10 percentage points more available gain than the strongest equal-count rival in both pooled slices after any single-round deletion?

## Machine-readable predictions

Write raw recovery advantages and the three decision indicators to `results/metrics.json` under `allocation_cover`. Each indicator is 1 when its inclusive raw criterion holds and 0 otherwise. The engine’s strict comparator checks the indicators against 0.5. Omit all three indicators on invalid or undefined results.

```predictions
- claim: C-0126
  role: win
  metric: overall_margin_met
  group: allocation_cover
  direction: above
  threshold: 0.5
  why: "The smallest overall advantage is at least 10 percentage points of available gain."
- claim: C-0126
  role: win
  metric: late_margin_met
  group: allocation_cover
  direction: above
  threshold: 0.5
  why: "The smallest advantage in rounds 100–200 is at least 10 percentage points of available gain."
- claim: C-0126
  role: kill
  metric: overall_no_advantage
  group: allocation_cover
  direction: above
  threshold: 0.5
  why: "Even the largest overall advantage is at most zero percentage points of available gain."
```

## Hypotheses under test and predictions

| Explanation | Prediction |
|---|---|
| C-0126 (pooled allocation coverage improves gain recovery) | Coverage clears the 10-point margin in both pooled slices under every single-round deletion. |
| Feasibility, order, random selection, or score prediction explains recovery | One or more simple rivals closes the margin. If the best rival matches or beats coverage overall under every deletion, the pooled hypothesis fails. |

## Design

- **Manipulated variable.** For each cap, initialize the representative set with its entering incumbent, breaking incumbent ties by earliest archived row. Use normalized Hamming distance on per-linear weight bits, per-layer key and value cache `(bits, group size)` tuples, and per-layer pruning settings for each cache stream. At each step, select the row with the largest nearest-representative distance across the caps it fits, and add it to every such cap’s representative set. Break ties by SHA-256 of canonical allocation JSON and then original row ID. If necessary, fill any remaining slots from infeasible rows in hash order.
- **Equal-count rivals.** Take the first 25 archived rows, use the same coverage algorithm with absolute GiB distance, compute exact uniform-subset recovery, or rank by the mean calibration score of all earlier rows tied for nearest Hamming distance. The score ranker considers rows fitting at least one cap first and uses the coverage tie and fill rules. Compute all five policies on every batch.
- **Controls.** Use the exact ten caps from `archs.csv` and the same archive proposals, entering incumbents and complete stored Jensen–Shannon divergence scores \(J\). Compute memory with weight groups of 128, context of 16,384 tokens, cache quantization residual of 128 tokens, the repository’s 32-token ThinK residual, and an eight-token attention sink. Lock selections before revealing current scores. Advance the common history with all 50 scores only after scoring all policies.
- **Sanity tests.** Verify the 520 seed rows, all 200 append boundaries, positive feasible entering scores, and all ten final minima against the CSV’s scores and allocations. Plant one feasible improving row among 50 and require 50% expected uniform recovery. Check exact-cap eligibility, exclusion of an over-cap representative, and 25 unique selected row IDs. Permuting current scores must preserve selections. Permuting row order while retaining original IDs must preserve geometry and ranker selections. Test the inclusive decision boundaries at exactly +10 and 0 percentage points.
- **CPU smoke test.** Build the runner first. From the experiment engine root, set `RLOOP_TICKET` to the newly assigned ticket ID and run the first real round with the planted checks. Use the same runner with `--all-rounds` for the full replay after the smoke test passes.

```bash
python -m rloop job --exp "$RLOOP_TICKET" --gpus 0 --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "cd /login2-data/leesangjun/SJ/actquant/search && python3 -B -u tests/rloop/pooled_feasible_cover_replay.py --round 1"
```

## Metrics

- **Primary.** For entering score \(I\) and best selected feasible score \(J_s\), recovered gain is \((I-\min(I,J_s))/I\), with zero gain if no selected row fits. Pool by dividing summed recovered gain by summed full-batch gain and multiplying by 100. For uniform selection, clip each row to the incumbent if infeasible or worse, sort the 50 resulting scores, and weight rank \(k\) by \(\binom{50-k}{24}/\binom{50}{25}\) for \(k=1,\ldots,26\). Compare coverage with the highest-recovery rival separately in each full slice and each whole-round deletion. Keep the historical state fixed when deleting a round from the calculation.
- **Secondary.** Report all per-cap recoveries, productive-round counts, largest gain shares, strongest rival for each slice, and recovery on the rounds that first reach the final target-cap minima. Mark undefined ratios and report the two target caps descriptively.

## Decision rule

| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Minimum overall and late pooled advantages each at least +10 percentage points | The fixed-trace effect warrants a live equal-evaluation trial. | Seek audited support for C-0126. | A, then P for the live trial if endorsed. |
| Maximum overall pooled advantage at most 0 percentage points | A simpler policy matches or beats coverage even under the most favorable deletion. | Seek audited refutation of C-0126. | A. |
| Other valid result or an undefined primary ratio | The replay gives insufficient grounds to advance. | Keep C-0126 hypothesized. Suppress machine scoring for undefined primary ratios. | A. |
| Integrity or sanity failure | The replay cannot be interpreted. | Keep C-0126 hypothesized and suppress machine scoring. | D after diagnosis. |

## Budget

- Max GPU-hours: 0.
- Max wall-clock: 15 minutes of job runtime for the smoke test and two hours for the full CPU replay, excluding queue wait.

## Pseudocode

```text
validate input paths, boundaries, exact caps and final minima
run planted fixtures and initialize the shared history from seed rows
for each chronological batch:
    form entering incumbents and lock each deterministic policy's choices
    reveal scores and compute all recoveries, including exact uniform expectation
    append all 50 rows to the historical state
report pooled and per-cap results, then score the valid whole-round deletions
```
~~~

~~~brief
**What changed.** The original replay stopped at admission, and a spot check of the archive showed that its late-round comparison could never meet the registered evidence requirement.

**Question.** Can choosing 25 of 50 compression proposals to cover distinct feasible allocations recover more calibration gain than simpler methods using the same number of complete evaluations?

**Result.** E-0031 (half-batch compression-search replay) launched no jobs. One Qwen3-8B trajectory has two productive late rounds at 5.155 gibibytes and one at 5.762 gibibytes, versus five required at each cap. The replacement asks whether coverage beats the strongest rival by at least 10 percentage points of available calibration gain across all ten caps, both overall and late.

**Why we think so.** The engine audit confirms the admission failure. I reproduced the archived minima at all ten caps and counted the rounds that improved them. We don’t know yet whether coverage beats the rivals. The cheapest check is the pooled replay.

**What would prove it wrong.** On a valid replay, a simpler policy matches or beats coverage overall even after the single-round deletion most favorable to coverage.

**Disagreements.** Independent review of the redesign is pending.

**Next.** Run a one-round smoke test, then the pooled replay. The budget is zero graphics processing unit hours and up to two hours of central processing unit job runtime for the full replay after the smoke test.
~~~

The fixed archive can decide the pooled recovery claim. An independent live search is needed to test transfer to the two target caps. [INFER]

```vote
next: A
focus: [C-0126]
reason: "Queue the pooled half-batch replay for C-0126 (pooled allocation coverage improves gain recovery), then analyze whether coverage beats the strongest equal-count rival across all ten caps overall and late."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: normal
escalate: false
escalate_reason: ""
```