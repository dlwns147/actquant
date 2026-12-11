# Prereg check (engine)

The engine cannot queue these preregistrations as written. Re-emit **every** `~~~prereg` block below, unchanged except for what is listed for it. Keep the order. Do not change the design beyond that; a missing input is fixed by naming the file that exists (see the listing), by building it inside the experiment, or by `Depends on` the queued experiment that writes it.

- prereg 1: the target 1.6 is written to 1 decimals but its tolerance is 1e-12: give the target as a formula or computed value, or a tolerance no tighter than its written precision

## Your preregs

~~~prereg
# Preregistration — Batch gain at deployment caps

**In plain words.** Replay fixed streams of compression proposals at the same evaluation allowance per policy. Test whether buying a set of proposals with complementary predicted gains saves complete evaluations on the way to the best archived scores at the two primary memory caps.

- Type: poc
- Target claims: C-0134 (batch gain at deployment caps).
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
- claim: C-0134
  role: win
  metric: both_targets_both_traces_save_one_batch
  group: cap_gain
  direction: above
  threshold: 0.5
  why: "The policy reaches all four targets and leads the fastest comparator in every cell by at least 25 complete evaluations."
- claim: C-0134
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
- Known-answer / sanity test: With two caps and three candidates having forecast gain vectors \((0.9,0),(0.8,0),(0,0.7)\) and two slots, greedy selects the first and third and obtains \(1.6\) within \(10^{-12}\). Check exact-cap inclusion, unique selections, score-permutation invariance before reveal, and a planted late hit versus a right-censored miss. Verify the hypervolume implementation on a small exact union of boxes.

## Metrics

- Primary: Number of post-seed complete evaluations by the end of the first selected round that reaches the minimum feasible score in the verified archive prefix, separately by trajectory and primary cap. A tied feasible minimum counts. Report the first available round and oracle headroom. With equal total replay cost \(H\), credit a reached target against a censored rival only with the conservative lead \(H-T_{\rm hit}\). A missed target cannot count as a win. A cell where every shortlist misses or the target is already in the seed set is uninformative. Omit win and kill indicators unless all four cells are informative and input checks pass.
- Secondary: Raw timing and censoring for all rivals and all caps, pooled and per-cap within-round gain recovery, final selected score, and CPU acquisition time. Write Boolean decision metrics as 0 or 1 in `results/metrics.json` and one summary unit per trajectory.

## Decision rule

| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Targets reached with at least 25 evaluations saved in all four cells | The policy merits a test with its own live search feedback. | Seek audited support for fixed-stream recovery. | A |
| No lead in any of four informative cells | The strongest rival suffices across the measured targets. | Seek audited refutation of C-0134 for this setting. | A |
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
~~~

~~~prereg
# Preregistration — One-edit repair from the next larger cap

**In plain words.** Compare two proposals from the same logged round that use exactly the same memory. One must be a single legal edit from the incumbent at the next larger cap, and the other a single legal edit from the incumbent at the tight cap. Count usable matches before comparing their stored calibration scores.

- Type: poc
- Target claims: C-0135 (one-edit repair from larger cap).
- Code change: new
- Depends on: none
- Size: The same two seed-0 archives, with at most one matched pair per target cap and round. The independent unit is the trajectory. Each round contributes at most two paired record comparisons. Their frequency and between-run variation are unknown. Require the decision to survive deletion of any whole round and require a discordant record outcome at each primary cap for each archive.
- Inputs: `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Llama-3.1-8B-Instruct_eps_moo4_keep/iter_200.stats`, `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Llama-3.1-8B-Instruct_eps_moo4_keep/iter_history.json`, `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Qwen3-8B_elites_genome/iter_200.stats`, `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Qwen3-8B_elites_genome/iter_history.json`, `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv`, `/login2-data/leesangjun/SJ/actquant/search/config/llama.json`, `/login2-data/leesangjun/SJ/actquant/search/config/qwen3.json`, `/login2-data/leesangjun/SJ/actquant/search/utils/__init__.py`, `/login2-data/leesangjun/SJ/actquant/search/utils/func.py`, `/login2-data/leesangjun/sbatch/actquant/cpu_job.sh`.
- Start from: Use the feature encoding and memory calculation in `tests/rloop/pooled_feasible_cover_replay.py` as implementation references. Build a separate runner for incumbent and one-edit matching.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "cd /login2-data/leesangjun/SJ/actquant/search && python3 -B -u tests/rloop/cross_cap_repair_replay.py --archive qwen-genome --round 1 --smoke"`
- Expected fields: Archive, round, adjacent caps, prior parent IDs and scores, eligible child counts, exact-byte match count, selected pair IDs, edited coordinate, feasibility checks, and record-improvement flags after reveal. A real round with zero matches should emit a valid zero count.
- Question: Does a larger-cap parent produce more new tight-cap records than direct mutation at equal child bytes and evaluation count?
- Rival mechanism: The larger parent depends on the capacity removed by the feasibility edit. At matched bytes and equal evaluation count, direct tight-cap mutation should match or exceed the repair record rate.
- Threshold basis: One additional incumbent replacement is the smallest observable event that changes the archive's search state. Require at least one net replacement on each trace after any one-round deletion before paying for newly generated proposals.

```predictions
- claim: C-0135
  role: win
  metric: robust_extra_record_on_both_traces
  group: cross_cap_repair
  direction: above
  threshold: 0.5
  why: "Each informative trace has at least one more record-improving repair after every whole-round deletion and in the full sample."
- claim: C-0135
  role: kill
  metric: neither_trace_has_positive_record_advantage
  group: cross_cap_repair
  direction: above
  threshold: 0.5
  why: "Neither informative trace shows a positive net record gain under any whole-round deletion or in the full sample."
```

## Hypotheses under test and predictions

| Explanation | Prediction |
|---|---|
| Larger-cap incumbents transfer useful joint precision placements | Repaired children set more new tight-cap records than the matched direct mutations. |
| Direct feasible mutation already captures the useful local variation | Matched direct mutations tie or beat repairs in record count. |

## Design

- Manipulated variable: Parent source. For each round and each target cap, identify the best previously scored feasible tight-cap allocation and the best previously scored feasible allocation at the immediately larger CSV cap. Break parent ties by earliest row. Test transfer only if the larger incumbent exceeds the tighter cap.
- Strongest simple baseline: A child exactly one legal edit from the tight-cap incumbent. Count a weight setting, a cache `(bits, group size)` tuple, or a pruning setting at one coordinate as one edit. Use the same encoding and legality checks for both arms. Exclude children qualifying for both arms and allocations already evaluated before the round.
- Controlled variables: Compare within archive, round, target cap, and exact child bytes. Choose one pair by lexicographic order of canonical allocation hashes and row IDs among exact-byte matches, before revealing current scores. Record zero-match rounds and all available match counts. Update both incumbents only after reveal using the common history. Use project-search parents only. Validate and use the same logged archive prefixes, memory parameters, and cap source as C-0134.
- Seeds / independent items: Two trajectories. Count structural overlap first. For outcome interpretation, require at least one discordant record pair at each target cap in each trajectory. Keep repeated caps and reused rows within their trajectory and delete entire rounds jointly.
- Known-answer / sanity test: A larger parent above cap and a same-byte pair exactly at cap, both one legal edit from their respective parents, must match. Moving one child one byte above cap or changing a second coordinate must discard it. Swapping current scores must preserve the chosen pair and reverse the signed difference for a discordant record.

## Metrics

- Primary: On each trajectory, sum paired differences of the indicator that a child strictly beats the common entering tight-cap score. Compute the minimum and maximum over the undeleted trace and every single-round deletion. Write the decision metrics as 0 or 1 only if both traces pass integrity and matched-opportunity checks.
- Secondary: Per-cap discordant counts, overlap counts, excluded dual-eligible counts, and paired fractional incumbent gain. Report opportunities lost to a larger incumbent that already fits the tight cap, lack of a one-edit child, or lack of an equal-byte counterpart.

## Decision rule

| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Robust net gain of at least one record on each informative trace | Cross-cap parent choice warrants a prospective matched generation trial. | Seek audited support for the archive comparison. | A |
| Best net gain is at most zero on both informative traces | Direct mutation is sufficient on the matched support. | Seek audited refutation of C-0135 on that support. | A |
| Sparse matches, no discordant records at a target, or mixed effects | The archive cannot decide whether to adopt the generator. | Keep hypothesized and report the limiting support. | A |
| Integrity or sanity failure | The matched comparison is invalid. | Withhold decision indicators. | D if recoverable |

## Budget

- Max GPU-hours: 0.
- Max wall-clock: One CPU hour, excluding queue wait.

## Pseudocode

```text
validate histories and compute integer bytes and canonical setting vectors
for archive, round and target cap:
    choose entering parents from prior scores
    identify exclusive legal one-edit children from current allocation vectors
    count and lock one exact-byte pair without using current scores
    reveal scores, record paired incumbent replacements and advance history
apply opportunity checks and whole-round deletion within each archive
emit per-trajectory summaries and the guarded decision indicators
```
~~~

---

**Before you finish:** your answer must contain a `~~~prereg` block, exactly in the format given above.
