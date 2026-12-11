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
