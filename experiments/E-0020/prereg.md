# Preregistration — E-new: Band-uniform memory-feasible sample versus knapsack on a frozen fresh six-task panel (redesign of E-0013)

**In plain words.** We draw 20 compression allocations at random for each of two memory budgets, using the same weight, cache and pruning choices as the search. Each draw is restricted to allocations that spend within 0.05 GiB of the budget, so it is compared with the knapsack at equal memory. We score them and the knapsack on the same new items and count how many tie or beat the knapsack. No winners at either budget refutes "at least 10% of random allocations match the knapsack". At least two reproducible winners refutes "at most 1% do". One winner at a budget leaves both open. The experiment also records how random allocations fail key-value retrieval.

- Type: discriminative
- Target claims: C-0038 (at least 10% of band-feasible configurations are winners), C-0046 (at most 1%); secondary observations for C-0055, C-0043, C-0079
- Code change: small (new band sampler and analysis files; scorer unchanged)
- Depends on: none
- Inputs:
  - `/NAS/SJ/actquant/rloop/experiments/E-0013/results/panel/panel_items.jsonl` and `split.json` (100 clusters per task, context text included; large file, its head and tail are in the bundle).
  - `.../results/fresh/fresh_keys.json` and `cluster_map.json`.
  - `.../results/frame/frame.json` (byte tables; present in the bundle).
  - `.../results/pilot/` (timing and the pilot outputs; present).
  - `tests/rloop/e0013_frame.py`, `e0013_sample.py`, `e0013_mkcfgs.py`, `e0013_score2.py` and `e0013_analyze.py` (listed in the repository).
  - Knapsack architectures `save/awq_table/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals/archs.csv`, rows 7 and 13.
  - The Qwen3-8B checkpoint and AWQ setup that `e0013_score2.py --w_method awq` already used.
  - I could not list the panel directory and the archive directory in this design session, so the executor must run `ls` on them first. If one is missing, rebuild it with `e0013_prep.py ... --max_m 100` or send the design back.
- Start from: `tests/rloop/e0013_frame.py` (class `Frame`) and `e0013_sample.py`. Add the new files `e0013b_frame.py` (class `BandFrame`) and `e0013b_sample.py` (mode `draw` with `--delta_gib 0.05`). The scorer `e0013_score2.py` is unchanged. Copy `e0013_analyze.py` to `e0013b_analyze.py` with the fixed failure definition below.
- One-item command (the E-0013 attempt-3 smoke command, from `/login2-data/leesangjun/SJ/actquant/rloop`):
  `python -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop job --exp E-0020 --gpus 1 --slurm=--partition=A100-80GB --slurm=--qos=add_hpgpu --slurm=--exclude=n65,n84,n49,n80,n60 -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/e0013_score2.py --w_method awq --seed 0 --cfgs knap:7 --panel /NAS/SJ/actquant/rloop/experiments/E-0013/results/panel/panel_items.jsonl --m 1 --out <results>/smoke"`
  This command ran in E-0013, and the knapsack replay matched the archive on 20 items.
- Expected fields (one jsonl row per item): `cfg, task, cluster, score, metric, metrics, parsed_output, output, gen_ids, generated_tokens, max_new_tokens, hit_max, context_tokens, answer, top20_ids, top20_logits, input_sha256, memory_bytes`.
- Question (one sentence): On a frozen fresh six-task panel, how many configurations drawn uniformly from the allocations that spend within 0.05 GiB below the budget match or beat the knapsack at 5.155 and 5.762 GiB, and does that count survive item resampling?

## Machine-readable predictions
```predictions
- claim: C-0038
  role: kill
  metric: c0038_refuted_flag
  group: band_uniform
  direction: above
  threshold: 0.5
  why: "The flag is 1 when no draw ties or beats the knapsack at either budget and that outcome recurs in at least 80% of item resamples; this has probability at most 1.5% if at least 10% of band draws are winners at each budget, so the 10% hypothesis is dead."
- claim: C-0038
  role: win
  metric: c0038_supported_flag
  group: band_uniform
  direction: above
  threshold: 0.5
  why: "The flag is 1 only if the simultaneous 97.5% lower bounds on winner prevalence reach 10% at both budgets with at least 80% reproduction; with 20 draws this requires about 8 or more winners at each budget, which would support the hypothesis."
- claim: C-0046
  role: kill
  metric: c0046_refuted_flag
  group: band_uniform
  direction: above
  threshold: 0.5
  why: "The flag is 1 when at least 2 draws tie or beat the knapsack at some budget and this recurs in at least 80% of item resamples; this has probability at most 3.4% if prevalence is at most 1% at each budget, so the far-tail hypothesis is dead."
- claim: C-0079
  metric: jsonkv_nearmiss_share
  group: band_uniform
  direction: above
  threshold: 0.5
  why: "At least half of failed json_kv outputs sharing the correct value's first 8 characters would repeat the pilot pattern on fresh configurations."
- claim: C-0055
  metric: jsonkv_nearmiss_share
  group: band_uniform
  direction: above
  threshold: 0.5
  why: "A near-miss majority among failures is what the copy-corruption hypothesis predicts; observational only, no payload exchange."
- claim: C-0043
  metric: jsonkv_rival_value_share
  group: band_uniform
  direction: above
  threshold: 0.25
  why: "A collision mechanism predicts that a sizeable share of failures is a complete value belonging to another record; below 10% would speak against it for these configurations."
```

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0038: at least 10% winners at each budget | At least one winner at each budget, with probability at least 77% at exactly 10% (87.8% per budget). | Zero winners at both budgets becomes likely, at least 67% if prevalence is at most 1%. |
| C-0046: at most 1% winners at each budget | Fewer than 2 winners at both budgets, with probability at least 96.6%. | At least 2 winners at some budget, with probability 64% (two budgets, per-budget 60.8%) at 10% prevalence. |
| Panel noise (either claim) | The decision recurs in at least 80% of cluster-bootstrap resamples. | Reproduction below 80%: the fresh-item conclusion is inconclusive and statuses do not change. |
| C-0055 (near-miss copy) vs C-0043 (record collision), observational | Near-miss share of failed json_kv at least 50%, rival-value share below 25%. | Rival-value share at least 25% (collision) or both shares small ("other" dominates). |

## Design
- **Manipulated variable:** the configuration. 20 draws per budget, uniform over the band, versus the unchanged knapsack.
- **Sampling frame (frozen before scoring; `frame.json` of E-0013 is reused, so legal choices and byte costs are unchanged).** Per layer: 7 weight linears at {2, 3, 4} bits; K and V at 7 (bits, group) options × 5 ThinK pruning values. Memory is the search's own byte formula, equal to `get_net_info` (max difference 0 on 52 configurations).
- **Band.** F_b = {b − δ ≤ memory ≤ b}, with b in bytes = floor(budget × 2^30) and δ = 0.05 GiB = 53,687,091 B.
  - Count in deficit orientation as described above, and use exact-byte rejection at both ends.
  - The same b-bytes formula applies to the knapsack, which is within 15 KB of b at both budgets.
- **Seeds.** 515501 for 5.155 GiB and 576201 for 5.762 GiB (sampling); the pilot seed 9001 is excluded. Draws are made without replacement, with exact duplicates rejected. Scoring is deterministic given the configuration (checked by the repeat run below).
- **Controlled variables:** Qwen3-8B, 16K context (`LONGBENCH_MAXLEN=16384`), decoding as in E-0013, A100-80GB only, the 100-cluster-per-task panel, scorer `e0013_score2.py --w_method awq --seed 0`. At least two-thirds of every task's fresh clusters stay reserved, because the panel takes 100 of the 124 eligible json_kv clusters and `split.json` shows 249 of 373 reserved.
- **Strongest simple baseline:** the knapsack, unchanged (archs.csv rows 7 and 13), run on this panel at both budgets. The optional s0le side comparator is not run.
- **Sizing (decision it informs).** Does a verdict-scored random pool contain knapsack-level configurations at equal memory? The smallest effect is 10% versus at most 1% prevalence, and the panel resolves differences of about 2 points.
- **Seeds / items:** n = 20 draws per budget, 100 clusters per task (600 items), B = 2,000 bootstrap resamples. P(no winner at both | 10%) ≤ 1.5%; P(at least 2 at some budget | ≤1%) ≤ 3.4%.
- **Known-answer / sanity tests (any failure gives outcome I).**
  1. *Band uniformity on an enumerable toy space:* with 4 layers, a lower and an upper band edge, and 10^5 draws, chi-square p > 0.01, zero draws outside the band, and first-choice frequencies matching the exact counts.
  2. *Band count on the real frame:* the float64 deficit-orientation DP and an exact big-integer DP at a 1 MiB unit agree to relative 1e-9 at both budgets. Report acceptance (at least 50% required), and the mean, standard deviation and maximum of frame memory. These should be near 5.31, 0.053 and 6.377 GiB, which also checks C-0078.
  3. *Every accepted draw is in band:* b − δ ≤ bytes ≤ b, and bytes equal `get_net_info`.
  4. *Archived replay:* the knapsack at 5.155 GiB on the 20 archived HELMET-200 items matches the stored tokens (already passed in E-0013 attempt 2; rerun only if the scorer changes).
  5. *Self-comparison:* scoring the knapsack output against itself gives all differences exactly 0 and counts as a match.
  6. *Planted effect:* a +2-point shift planted in one synthetic configuration's per-cluster scores is recovered inside its bootstrap interval.
  7. *Determinism:* one band draw is run twice; per-item scores agree on at least 99% of items.
- **Budget gate.** Smoke test on 1 item per task first; then jobs of 3 configurations each, skipping configurations whose output is already complete.

## Metrics
- **Primary:** W_b = number of draws at budget b whose equal-weighted six-task mean paired difference from the knapsack is at least 0. Derived flags:
  - `c0038_refuted_flag` = 1 if W_5.155 = W_5.762 = 0 and that outcome recurs in at least 80% of bootstrap resamples.
  - `c0046_refuted_flag` = 1 if some W_b ≥ 2 and that recurs in at least 80% of resamples.
  - `c0038_supported_flag` = 1 if the simultaneous 97.5% lower bounds on prevalence reach 10% at both budgets and reproduction is at least 80%.
- **Item-precision gate:** resample clusters within each task, with the same draw for every configuration and the knapsack, and recompute every difference and every W_b. A draw is "near zero" if its 95% bootstrap interval for the mean difference covers 0.
- **Secondary (always per task and per budget, with generated tokens and logits):**
  - the distribution of draw-minus-knapsack differences, the best draw's deficit (selection-biased, so also reported by split-half), and each draw's memory deficit from b;
  - exact finite-population prevalence bounds from the counted band size;
  - json_kv typology, using the fixed failure definition (failed = first parsed value is not a well-formed UUID, or the score is 0):
    - `jsonkv_nearmiss_share` = share of failed outputs with a common prefix of at least 8 characters with the gold value and not equal to it;
    - `jsonkv_rival_value_share` = share equal to another record's value in the context (parsed from the stored context);
    - degenerate-repetition share (the last 8 characters repeat one or two characters).
    - If the context cannot be parsed, report "not assessable" and the C-0043 row is outcome I.
  - on banking77 and clinic150, the decision-token logit margin (chosen label minus runner-up) on items won and lost; the first-token top-20 logits for all tasks;
  - for each winner and the nearest miss at each budget, the share of net gain from items where the knapsack output is a format failure and the draw's is not. At 50% or more the winner is flagged "format-driven" but still counted.

## Decision rule (outcome → next action)
The rules are checked in order. A failed sanity test or a cost stop gives outcome I for both claims. A claim's status changes only if its decision reproduces in at least 80% of resamples; otherwise the counts are recorded as fixed-panel observations.

| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| W = 0 at both budgets, reproduction ≥ 80% | Winners are rarer than 10% at at least one budget at equal memory; prevalence below 13.9% at each (95%). | C-0038 → refuted. C-0046 unchanged. | A. Escalate for the PI: this does not by itself satisfy charter §8 ("no knapsack-beating configuration"), because 40 draws cannot show non-existence. |
| W = 0 at both budgets, reproduction < 80% | Zero on this panel but not robust to items. | None. | A. A new item panel for the same locked configurations. |
| W ≥ 1 at either budget, but no budget with W ≥ 2 reproduced | Not refuted. | C-0038 stays hypothesized with per-budget bounds; supported only if the 97.5% lower bounds reach 10% at both budgets with reproduction ≥ 80%. | A. |
| W ≥ 2 at some budget, reproduction ≥ 80% | The knapsack is not in a ≤1% tail at that budget. | C-0046 → refuted. | A, then P to propose selectors over the verdict-scored pool (oracle bound first; selection cannot use verdict items). |
| W ≥ 2, reproduction < 80% | Exceedance on this panel only. | None. | A. |
| W < 2 at both budgets | Consistent with a far tail but also with 1–10%. | C-0046 stays hypothesized. | A. |
| Winners flagged format-driven | The score gain is a scoring artefact for that draw. | The winner still counts; report both. | A. |
| Typology rows | Observational for C-0055, C-0043, C-0079. | No status change from this experiment. | A. |

Mixed counts apply the C-0038 and C-0046 rows independently. For example, W = (2, 0) leaves C-0038 hypothesized and refutes C-0046 if reproduction is at least 80%.

## Budget
- Max GPU-hours: projected about 26 A100-80GB GPU-hours (43 runs × 0.55 + container overhead 1.4 + smoke 0.2). No new launches at 34, hard stop at 40, far under the 64 cap. An experiment incomplete at 40 is outcome I.
- Max wall-clock: 48 hours (parallel A100 jobs, many pending in the queue).

## Pseudocode
```
frame = load(E-0013/results/frame/frame.json)                       # byte tables, unchanged
assert toy_band_uniformity() and band_count_matches_exact_int_dp() and byte_formula_matches_get_net_info()
for b in (5.155, 5.762):
    bf = BandFrame(frame, bytes(b), delta=53687091, orient="deficit", unit=16384)   # superset lower edge ceil(D_lo/u)-324, upper floor(D_hi/u)
    draws[b] = 20 uniform draws w/o replacement, exact-byte rejection at both ends, seed_b
    assert all(b - delta <= bytes(d) <= b for d in draws[b]); log acceptance, memory stats
smoke(knap:7, m=1); run knapsack knap:7 and knap:13 and 40 draws + 1 repeat on panel m=100 (3 configs per job)
for each cfg, task, cluster: per-item score, generated tokens, top20 logits, memory_bytes
D[cfg][task][cluster] = score(cfg) - score(knapsack_b)               # keep per cluster
W_b = count(mean_task(mean_cluster(D)) >= 0)
bootstrap 2000 resamples of clusters within task (shared across cfgs) -> W_b^r, flags^r
reproduction = mean(decision^r == decision_observed)
json_kv typology: nearmiss / rival value / degenerate repetition shares of failed outputs
report per task, per budget, tokens and logits, prevalence bounds from counted band size
```
