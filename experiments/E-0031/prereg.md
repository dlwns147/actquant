# Preregistration — Recovering feasible batch improvements at half cost

**In plain words.** Give each policy the same 50 logged proposals per round and charge it for 25 complete evaluations. Advance allocation coverage only if it recovers more of the available improvement than the strongest rival overall and where the target-budget records arrived late.

- Type: discriminative
- Target claims: C-0120 (feasible allocation coverage improves batch yield), under C-0114 (multi-budget compression-search efficiency).
- Code change: small
- Depends on: none
- Size: A census of one search trajectory, comprising 520 seed evaluations, 200 sequential batches of 50 proposals and ten nested memory caps. The sole independent search unit is the trajectory. Conditional replay has zero Monte Carlo noise because the random rival is integrated exactly. Between-search noise is unknown. Within-trace sensitivity is measured by deleting one whole round at a time. The minimum actionable advantage is 10 percentage points of available gain.
- Inputs: Under `/login2-data/leesangjun/SJ/actquant/search/`, use `save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats`, `save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_history.json`, `save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv`, `config/qwen3.json`, `tests/analysis/pick_convergence.py` and `utils/func.py`. The job wrapper is `/login2-data/leesangjun/sbatch/actquant/cpu_job.sh`. Paths were checked. The final-minima CSV is for cap values and verification.
- Start from: Reuse the memory accounting and round-boundary logic of `tests/analysis/pick_convergence.py` in `tests/rloop/feasible_cover_replay.py`. The executor creates the runner before the smoke test.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "cd /login2-data/leesangjun/SJ/actquant/search && python3 -u tests/rloop/feasible_cover_replay.py --round 1"`
- Expected fields: Round, exact cap, entering score, full-batch best score, policy, selected row identifiers, evaluation count, feasible best score, normalized recovered gain, distance diagnostics and sanity status. For uniform selection, report the expected gain and omit selected identifiers.
- Question: Does feasible allocation coverage recover materially more of the attainable calibration improvement than every equal-count rival?

## Machine-readable predictions

All metrics below are percentage-point advantages over the highest-recovery rival on the corresponding slice or deletion. Emit one scalar per metric in the `allocation_cover` group. `lower` is the minimum over the full slice and all whole-round deletions. `upper` is the maximum over those values. Apply inclusive thresholds on unrounded values.

```predictions
- claim: C-0120
  role: win
  metric: overall_advantage_lower_pp
  group: allocation_cover
  direction: above
  threshold: 10
  why: "A ten-point minimum advantage establishes a material pooled improvement on the archive."
- claim: C-0120
  role: win
  metric: late_advantage_lower_pp
  group: allocation_cover
  direction: above
  threshold: 10
  why: "A ten-point minimum advantage in rounds 100–200 rules out a win confined to early rounds."
- claim: C-0120
  role: win
  metric: late_5155_advantage_lower_pp
  group: allocation_cover
  direction: above
  threshold: 10
  why: "A ten-point minimum advantage at the 5.155 GiB cap makes the late result relevant at the first target."
- claim: C-0120
  role: win
  metric: late_5762_advantage_lower_pp
  group: allocation_cover
  direction: above
  threshold: 10
  why: "A ten-point minimum advantage at the 5.762 GiB cap makes the late result relevant at the second target."
- claim: C-0120
  role: kill
  metric: overall_advantage_upper_pp
  group: allocation_cover
  direction: below
  threshold: 0
  why: "A zero or negative advantage even after removing the most unfavorable round defeats the registered pooled claim."
```

## Hypotheses under test and predictions

| Explanation | Expected result |
|---|---|
| C-0120 (feasible allocation coverage improves batch yield) | The four registered advantages clear 10 percentage points. |
| Memory feasibility or exploitation explains the advantage | At least one equal-count rival closes the gap. |
| Proposal scarcity dominates | Most full batches offer no new record. Sparse late target-cap records can leave the replay unable to decide. |

## Design

- **Manipulated variable.** Which 25 of the 50 rows receive complete evaluations. For coverage, use normalized Hamming distance over per-linear weight bits, per-layer key and value cache `(bits, group size)` settings and per-layer pruning settings for each stream. Seed each cap with its historical best feasible allocation. Repeatedly select the proposal with the largest distance to its nearest feasible representative for any cap it satisfies. Add it as a representative at every cap it satisfies. Break ties by the hash of canonical allocation JSON and then by row identifier for duplicate allocations. Fill any slots left after feasible proposals are exhausted by hash order. Each selected row costs one evaluation.
- **Strongest simple baseline.** Compare separately with the archived first 25 rows, the same coverage rule using absolute GiB distance, and the exact expected gain from a uniform subset. Include a score-aware nearest-neighbor policy. For each current proposal fitting at least one cap, use the mean \(J\) of all previously evaluated allocations tied for its nearest Hamming distance. Rank by increasing predicted \(J\), with the same allocation hash tie-break, and take 25. Fill unused slots from infeasible rows by hash order. Use the highest recovery among these rivals for each metric slice. An exact uniform expectation uses rank \(k\) with probability \(\binom{50-k}{24}/\binom{50}{25}\) after replacing infeasible or worse-than-incumbent scores with the incumbent.
- **Controlled variables and data.** Use one Qwen3-8B trace at 16,384 tokens. Hold memory accounting, proposals, entering incumbents and complete scores fixed. Give the policies only permitted inputs before selection. Advance the common historical state with all 50 archived scores after each round. Give the historical predictor the 520 seed rows and only completed earlier batches.
- **Sanity tests.** Reproduce the historical final minimum at all exact caps and verify append boundaries, positive feasible entering scores and 50 rows per round. A planted pool with one feasible improvement among 50 must give 50% expected recovery under uniform selection. A closer over-cap allocation must never represent a tighter-cap proposal. Permuting hidden current scores must leave every selection unchanged. Permuting current rows must preserve the selected allocation multiset for the geometric and score-based policies.

## Metrics

- **Primary.** With entering score \(I\) and best selected feasible score \(J_s\), use gain \((I-\min(I,J_s))/I\), with zero gain for an empty feasible selection. Recovery is 100 times summed selected gain divided by summed full-batch gain within each registered slice. A proposal may serve multiple caps, so pooled recovery measures gain across deployment budgets. All deletion calculations remove the whole round together and retain the archived state entering other rounds.
- **Secondary.** Report every cap and rival, raw score changes, productive-round counts, full and selected coverage radii, within-batch pairwise distance spread, nearest-neighbor distance versus absolute \(J\) gap, and within-batch Spearman correlation of archived position with \(J\). At each target cap, report when the final minimum was first reached and how much of that round's available gain each policy recovered. These are descriptive where correlations or recovery denominators are undefined.

## Decision rule

| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| All four lower advantages are at least 10 points | Coverage merits a live equal-evaluation search trial. | Seek audited support for the finite-trace claim. | A, then P for the live test. |
| Overall upper advantage is at most zero on valid, informative data | A simple rival explains as much recoverable gain on the registered pooled metric. | Seek audited refutation of the archive claim. | A. |
| Other valid result, fewer than five productive late rounds at either target cap, or undefined scoring denominator | The archive is inconclusive for promotion. | Keep hypothesized. Suppress machine scoring when the information gate fails. | A. |
| Integrity or sanity check fails | Replay is invalid. | Keep hypothesized and suppress machine scoring. | D after diagnosis. |

## Budget

- Max GPU-hours: 0.
- Max wall-clock: 2 hours for one CPU job, following the one-round smoke test.

## Pseudocode

```text
validate archive boundaries, memory accounting, final minima and planted checks
initialize the shared history with the seed rows
for each batch in chronological order:
    reconstruct entering incumbents and freeze prior scores
    lock coverage, memory-only, archived-prefix and historical-ranker selections
    reveal current scores and calculate gains including exact uniform expectation
    append all current rows to the shared history
report pooled, late and target-cap recoveries and first attainment of final minima
if valid and informative, calculate whole-round deletion bounds and emit verdict metrics
```
