# Preregistration — One-edit repair from the next larger cap

**In plain words.** Compare two proposals from the same logged round that use exactly the same memory. One must be a single legal edit from the incumbent at the next larger cap, and the other a single legal edit from the incumbent at the tight cap. Count usable matches before comparing their stored calibration scores.

- Type: poc
- Target claims: C-0140 (one-edit repair from larger cap).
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
- claim: C-0140
  role: win
  metric: robust_extra_record_on_both_traces
  group: cross_cap_repair
  direction: above
  threshold: 0.5
  why: "Each informative trace has at least one more record-improving repair after every whole-round deletion and in the full sample."
- claim: C-0140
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
- Controlled variables: Compare within archive, round, target cap, and exact child bytes. Choose one pair by lexicographic order of canonical allocation hashes and row IDs among exact-byte matches, before revealing current scores. Record zero-match rounds and all available match counts. Update both incumbents only after reveal using the common history. Use project-search parents only. Validate and use the same logged archive prefixes, memory parameters, and cap source as C-0139.
- Seeds / independent items: Two trajectories. Count structural overlap first. For outcome interpretation, require at least one discordant record pair at each target cap in each trajectory. Keep repeated caps and reused rows within their trajectory and delete entire rounds jointly.
- Known-answer / sanity test: A larger parent above cap and a same-byte pair exactly at cap, both one legal edit from their respective parents, must match. Moving one child one byte above cap or changing a second coordinate must discard it. Swapping current scores must preserve the chosen pair and reverse the signed difference for a discordant record.

## Metrics

- Primary: On each trajectory, sum paired differences of the indicator that a child strictly beats the common entering tight-cap score. Compute the minimum and maximum over the undeleted trace and every single-round deletion. Write the decision metrics as 0 or 1 only if both traces pass integrity and matched-opportunity checks.
- Secondary: Per-cap discordant counts, overlap counts, excluded dual-eligible counts, and paired fractional incumbent gain. Report opportunities lost to a larger incumbent that already fits the tight cap, lack of a one-edit child, or lack of an equal-byte counterpart.

## Decision rule

| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Robust net gain of at least one record on each informative trace | Cross-cap parent choice warrants a prospective matched generation trial. | Seek audited support for the archive comparison. | A |
| Best net gain is at most zero on both informative traces | Direct mutation is sufficient on the matched support. | Seek audited refutation of C-0140 on that support. | A |
| Sparse matches, no discordant records at a target, or mixed effects | The archive cannot decide whether to adopt the generator. | Keep hypothesized. | A |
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
