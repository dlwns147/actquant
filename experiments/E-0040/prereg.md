# Preregistration — Batch gain at deployment caps

**In plain words.** Replay fixed streams of compression proposals at the same evaluation allowance per policy. Test whether buying a set of proposals with complementary predicted gains saves complete evaluations on the way to the best archived scores at the two primary memory caps.

- Type: poc
- Target claims: C-0139 (batch gain at deployment caps).
- Code change: new
- Depends on: none
- Size: Two independently generated seed-0 search trajectories, one Llama-3.1-8B trajectory with 199 logged rounds and one Qwen3-8B trajectory with 200. Rounds and caps are repeated measurements within each trajectory. Replay is deterministic, so within-file sampling noise is zero. A single missed late pick can dominate the result, and between-run variation is unknown. Require a full 25-evaluation nominal batch of savings in every primary cell.
- Inputs: `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Llama-3.1-8B-Instruct_eps_moo4_keep/iter_200.stats`, `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Llama-3.1-8B-Instruct_eps_moo4_keep/iter_history.json`, `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Qwen3-8B_elites_genome/iter_200.stats`, `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Qwen3-8B_elites_genome/iter_history.json`, `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv`, `/login2-data/leesangjun/SJ/actquant/search/config/llama.json`, `/login2-data/leesangjun/SJ/actquant/search/config/qwen3.json`, `/login2-data/leesangjun/SJ/actquant/search/utils/__init__.py`, `/login2-data/leesangjun/SJ/actquant/search/utils/func.py`, `/login2-data/leesangjun/sbatch/actquant/cpu_job.sh`.
- Start from: Use `tests/rloop/pooled_feasible_cover_replay.py` as a reference for feature encoding, memory, and score ranking. Port the magnitude-based four-objective acquisition geometry from `tests/elite_search.py` into the new replay. The references are used during implementation.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "cd /login2-data/leesangjun/SJ/actquant/search && python3 -B -u tests/rloop/deployment_cap_gain_replay.py --archive qwen-genome --round 1 --smoke"`
- Expected fields: Archive, round, seed and append bounds, cap bytes, candidate bytes, forecast, entering score, policy, selected row IDs, shortlist size, cumulative evaluations, first availability, hit status and sanity checks.
- Question: Does joint cap gain recover both archived target scores at least one nominal shortlist earlier than the fastest comparator on each trace?
- Rival mechanism: Historical score or byte rank already concentrates evaluations on the relevant candidates, or resource-axis hypervolume already provides the requisite diversity. The fastest comparator should then reach the same scores at least as cheaply on the same proposals.
- Threshold basis: Twenty-five complete evaluations are the cost of one nominal shortlist. A saving of that size at both primary caps on both traces warrants testing the policy in a live feedback loop. Zero savings everywhere leaves the simpler policy sufficient for this replay.

```predictions
- claim: C-0139
  role: win
  metric: both_targets_both_traces_save_one_batch
  group: cap_gain
  direction: above
  threshold: 0.5
  why: "The policy reaches all four targets and leads the fastest comparator in every cell by at least 25 complete evaluations."
- claim: C-0139
  role: kill
  metric: no_target_cell_has_evaluation_lead
  group: cap_gain
  direction: above
  threshold: 0.5
  why: "No informative target cell shows a lead over the fastest comparator."
```

## Hypotheses under test and predictions

| Explanation | Prediction |
|---|---|
| Joint cap utility finds complementary candidates | At the same shortlist size, the policy reaches both target scores earlier in evaluation count than the best rival on both archives. |
| Score or memory rank already finds the target candidates | One of the simple selectors or resource-axis hypervolume matches or beats joint cap utility. |

## Design

- Manipulated variable: Acquisition rule. For predicted score \(\hat J_i\) and entering feasible incumbent \(I_c>0\), set \(g_{ic}=\max(0,1-\hat J_i/I_c)\) for candidates within cap \(c\), and zero otherwise. Greedily maximize the sum over all ten caps of the maximum selected \(g_{ic}\). Use canonical allocation hash and stable row ID for ties, including zero marginal gains.
- Controlled variables: Use the same logged pool, allowance \(k=\min(25,n_{\rm round})\), prior rows, and entering incumbents per round. Fit no tunable parameters. Predict a candidate’s point score as the mean of all minimum-Hamming-distance prior scores, using intact per-layer settings and excluding every current-round score. Commit all lists before revealing the full batch and advancing common history. Apply hard cap bytes derived from the CSV budget column. Recompute bytes from model metadata at 16,384 tokens and the archived grouping, sink, and residual conventions. Use only the CSV budget column.
- Strongest simple baseline: Fastest per-cell policy among singleton score rank, singleton cap-gain rank, cap proximity, first \(k\) in archived order, and greedy magnitude hypervolume improvement on the project’s attention-bit, multilayer-perceptron-bit, effective-cache-bit, and score axes. Give hypervolume the same forecast and prior-only resource front and reference rule. Report the realized-score oracle over each full batch and the original full-batch evaluation count separately. Also report a cap-specific most-bytes-under-cap shortlist as a strong score-blind control for each cap. Each cap-specific list receives \(k\) slots in its own comparison.
- Model / data and units: One trajectory per archive. Verify protocols, finite complete scores, append boundaries and archive row counts. Use the verified 199-round Llama prefix for timing, with an explicit sensitivity report of whether its unlogged tail changes the target score. Use all verified Qwen3 rounds with their actual lengths. Document the archived model, generator and proposal-space differences.
- Known-answer / sanity test: With two caps and three candidates having forecast gain vectors \((0.9,0),(0.8,0),(0,0.7)\) and two slots, greedy selects the first and third and obtains \(1.6\) within \(0.1\). Check exact-cap inclusion, unique selections, score-permutation invariance before reveal, and a planted late hit versus a right-censored miss. Verify the hypervolume implementation on a small exact union of boxes.

## Metrics

- Primary: Number of post-seed complete evaluations by the end of the first selected round that reaches the minimum feasible score in the verified archive prefix, separately by trajectory and primary cap. A tied feasible minimum counts. Report the first available round and oracle headroom. With equal total replay cost \(H\), credit a reached target against a censored rival only with the conservative lead \(H-T_{\rm hit}\). A missed target cannot count as a win. A cell where every shortlist misses or the target is already in the seed set is uninformative. Omit win and kill indicators unless all four cells are informative and input checks pass.
- Secondary: Raw timing and censoring for all rivals and all caps, pooled and per-cap within-round gain recovery, final selected score, and CPU acquisition time. Write Boolean decision metrics as 0 or 1 in `results/metrics.json` and one summary unit per trajectory.

## Decision rule

| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Targets reached with at least 25 evaluations saved in all four cells | The policy merits a test with its own live search feedback. | Seek audited support for fixed-stream recovery. | A |
| No lead in any of four informative cells | The strongest rival suffices across the measured targets. | Seek audited refutation of C-0139 for this setting. | A |
| Mixed results or an uninformative cell | The traces do not establish a transferable lead. | Keep hypothesized. | A |
| Integrity or sanity failure | Timing is invalid. | Withhold decision indicators. | D if recoverable |

## Budget

- Max GPU-hours: 0.
- Max wall-clock: Two CPU hours, excluding queue wait.

## Pseudocode

```text
validate inputs, protocols, bytes and append boundaries
for archive:
    define verified prefix and offline target scores for evaluation
    initialize common history from seed rows
    for logged batch:
        forecast from common history
        lock equal-count policy lists using features, bytes and forecasts
        reveal complete scores and update timing, gains and common history
    compare timing with the fastest rival per cap using censoring bounds
emit per-trajectory summaries and the guarded decision indicators
```
