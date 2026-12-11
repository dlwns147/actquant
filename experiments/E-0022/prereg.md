# Preregistration — Band-uniform random allocations versus the knapsack on two self-built fresh panels (redesign of E-0020, itself a redesign of E-0013)

**In plain words.** We draw 20 compression allocations at random for each of two memory budgets (5.155 and 5.762 GiB). Each draw spends within 0.05 GiB below the budget, so it competes with the knapsack at equal memory. The experiment first builds, fingerprints and checks two disjoint sets of fresh items (CPU only). It then scores the draws and the knapsack on the first set. Any draw that ties or beats the knapsack is re-scored on the second set, and only then counts as a winner for the "far tail" claim. No winners at either budget refutes "at least 10% of random allocations match the knapsack". Two or more confirmed winners refutes "at most 1% do". One winner leaves both open.

- Type: discriminative
- Target claims: C-0038 (at least 10% of band-feasible configurations are winners), C-0046 (at most 1%); secondary observations for C-0055, C-0043, C-0079
- Code change: small (new band sampler, panel build wrapper and analysis files; scorer unchanged)
- Depends on: none
- Inputs:
  - `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals/archs.csv` (knapsack rows 7 and 13). E-0013 replayed knapsack row 7 successfully, so this file existed then.
  - `/login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0013_score2.py` (the scorer E-0013 ran in its smoke test).
  - Nothing under any `E-0013/results/` path is an input. The panels, frame, fresh-key and cluster files are built inside this experiment (step 0).
  - This design session could not list any directory outside the working folder. The executor therefore runs `ls` on `tests/rloop/` first. If `e0013_frame.py`, `e0013_sample.py`, `e0013_prep.py`, `e0013_mkcfgs.py` or `e0013_analyze.py` is missing, it re-creates the equivalent as a new file under `tests/rloop/` with a new name. It never edits an existing probe.
- Start from: `tests/rloop/e0013_prep.py` (panel build; run with `--max_m 100`), `e0013_frame.py` (class `Frame`, writes `frame.json`) and `e0013_sample.py`. Add `e0013b_frame.py` (class `BandFrame`), `e0013b_sample.py` (mode `draw`, `--delta_gib 0.05`) and `e0013b_build.py` (step 0 wrapper). Copy `e0013_analyze.py` to `e0013b_analyze.py` with the failure definition below. The scorer is unchanged.
- One-item command (from `/login2-data/leesangjun/SJ/actquant/rloop`; `<results>` is this experiment's results directory; run the CPU build first with `--max_m 1`, then):
  `python -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop job --exp E-0022 --gpus 1 --slurm=--partition=A100-80GB --slurm=--qos=add_hpgpu --slurm=--exclude=n65,n84,n49,n80,n60 -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/e0013_score2.py --w_method awq --seed 0 --cfgs knap:7 --panel <results>/panel/panel_items.jsonl --m 1 --out <results>/smoke"`
- Expected fields (one jsonl row per item): `cfg, task, cluster, score, metric, metrics, parsed_output, output, gen_ids, generated_tokens, max_new_tokens, hit_max, context_tokens, answer, top20_ids, top20_logits, input_sha256, memory_bytes`.
- Question (one sentence): On two frozen disjoint fresh six-task panels, how many configurations drawn uniformly from the allocations that spend within 0.05 GiB below the budget match or beat the knapsack at 5.155 and 5.762 GiB, and does that count survive item resampling and replication?

## Machine-readable predictions
```predictions
- claim: C-0038
  role: kill
  metric: c0038_refuted_flag
  group: band_uniform
  direction: above
  threshold: 0.5
  why: "The flag is 1 when no draw ties or beats the knapsack on the main panel at either budget and that outcome recurs in at least 80% of item resamples; this has probability at most 1.5% if at least 10% of band draws are winners at each budget, so the 10% hypothesis is dead."
- claim: C-0038
  role: win
  metric: c0038_supported_flag
  group: band_uniform
  direction: above
  threshold: 0.5
  why: "The flag is 1 only if at least 6 of 20 draws at each budget are confirmed winners (the exact one-sided Clopper-Pearson lower bound at level 0.9875 reaches 10%) with at least 80% reproduction; this would support the 10% hypothesis."
- claim: C-0046
  role: kill
  metric: c0046_refuted_flag
  group: band_uniform
  direction: above
  threshold: 0.5
  why: "The flag is 1 when at least 2 draws are confirmed winners (at or above the knapsack on both disjoint panels) at some budget and the main-panel count recurs in at least 80% of item resamples; this has probability at most about 1.7% per budget if prevalence is at most 1%, so the far-tail hypothesis is dead."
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
  why: "A near-miss majority among failures is what the copy-corruption hypothesis predicts; observational only."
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
| C-0038: at least 10% winners at each budget | At least one winner on the main panel at each budget, with probability at least 77% at exactly 10% (87.8% per budget). | Zero winners at both budgets, with probability at least 67% if prevalence is at most 1%. |
| C-0046: at most 1% winners at each budget | Fewer than 2 confirmed winners at both budgets, with probability at least 96.6%. | At least 2 confirmed winners at some budget: about 17% if true winners are exact ties and about 70% if they are 2 points better. |
| Panel noise (either claim) | Decision recurs in at least 80% of cluster-bootstrap resamples. | Below 80%: the conclusion is inconclusive and statuses do not change. |
| C-0055 (near-miss copy) vs C-0043 (record collision), observational | Near-miss share of failed json_kv at least 50%, rival-value share below 25%. | Rival-value share at least 25% (collision), or both shares small. |

## Design
- **Manipulated variable:** the configuration; 20 band-uniform draws per budget versus the unchanged knapsack.
- **Step 0 (CPU only, 0 GPU-h; runs through `python -m rloop job --gpus 0 --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G`).**
  1. Inventory: `ls` the repository's `tests/rloop/` and the knapsack arm directory, and record what exists. A missing `archs.csv` or scorer is outcome I with a clear message.
  2. Build the frame (`frame.json`: per-layer byte tables) with `Frame`, and check that its byte formula equals `get_net_info` on 52 configurations (max difference 0).
  3. Build panel P1: 100 clusters per task for json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, banking77 and clinic150, from items with zero overlap with the historical HELMET-200 verdict items. Overlap is checked by cluster key and by prompt sha256.
  4. Build panel P2: up to 100 further clusters per task, disjoint from P1 and from the historical items. For json_kv, regenerate with the json_kv generator and a new seed when fewer than 100 eligible reserved clusters remain, as the 12-03 PI-proxy directive allows. Each task needs at least 50 P2 clusters, else the replication check for that task is reported "not available", and any nominee that cannot be fully replicated blocks the C-0046 refutation (outcome I for it).
  5. The panel is outcome I if any task has fewer than 60 P1 clusters. Between 60 and 99, use all available and report the realized standard error.
  6. Write the sha256 of both panels, then rebuild P1 twice to check determinism (hashes equal).
- **Sampling frame.**
  - Per layer: 7 weight linears at {2, 3, 4} bits; K and V at 7 (bits, group) options × 5 ThinK pruning values.
  - Memory is the search's byte formula.
  - **Band.** F_b = {b − δ ≤ memory ≤ b}, b in bytes = floor(budget × 2^30), δ = 0.05 GiB = 53,687,091 B.
  - Counting uses a deficit-orientation dynamic program at unit 16,384 B with a superset lower edge (ceil(D_lo/u) − 324 units) and exact-byte rejection at both ends.
  - The same b-bytes formula applies to the knapsack, which is within 15 KB of b at both budgets.
- **Seeds.** 515501 for 5.155 GiB and 576201 for 5.762 GiB. The pilot seed 9001 is excluded. Draws are without replacement, with exact duplicates rejected.
- **Controlled variables:** Qwen3-8B, 16K context (`LONGBENCH_MAXLEN=16384`), decoding as in E-0013, A100-80GB only, scorer `e0013_score2.py --w_method awq --seed 0`. The knapsack and every draw see identical items in identical order.
- **Strongest simple baseline:** the knapsack (archs.csv rows 7 and 13) scored on both panels at both budgets. The s0le side comparator is not run.
- **Sizing (decision it informs).**
  - Does a verdict-scored random pool at equal memory contain knapsack-level configurations?
  - If zero at both budgets, a selector over a random pool has a prevalence bound below 13.9% (95%) per budget, and the charter §8 pivot is escalated to the PI. If winners exist, the pool supplies the first oracle-headroom bound for any later selector.
  - n = 20 draws per budget, 100 clusters per task, B = 2,000 bootstrap resamples. The paired six-task standard error is about 1.8 points (earlier prereg's estimate); the panel resolves about 2 points.
  - Expected: P(no winner at both | 10%) ≤ 1.5%; P(≥2 confirmed at some budget | ≤1%) ≤ 3.4%.
- **Known-answer / sanity tests (any failure gives outcome I).**
  1. *Band uniformity on an enumerable toy space:* 4 layers, 10^5 draws, chi-square p > 0.01, zero draws outside the band.
  2. *Band count:* the float64 DP and an exact big-integer DP at a 1 MiB unit agree to relative 1e-9 at both budgets. Acceptance rate at least 50%. Report mean, standard deviation and maximum of frame memory (expected near 5.31, 0.053 and 6.377 GiB, which also checks C-0078).
  3. *Every accepted draw is in band* and its bytes equal `get_net_info`.
  4. *Archived replay:* knapsack row 7 at 5.155 GiB on the 20 archived HELMET-200 items matches the stored tokens. It is rerun once here, because the environment may have changed since E-0013.
  5. *Self-comparison:* scoring the knapsack against itself gives all differences exactly 0 and counts as a match.
  6. *Planted effect:* a +2-point shift planted in one synthetic configuration's per-cluster scores is recovered inside its bootstrap interval.
  7. *Determinism:* one band draw run twice; per-item scores agree on at least 99% of items.
  8. *Panel checks from step 0:* determinism hashes equal, zero overlap with historical items, P1 and P2 disjoint.
- **Budget gate.** Smoke test on 1 item per task first. Then jobs of 3 configurations each, skipping those whose outputs are already complete.

## Metrics
- **Primary:** W_b = number of draws at budget b whose equal-weighted six-task mean paired difference from the knapsack on P1 is at least 0 ("apparent winners"). A draw is a **confirmed winner** if it is an apparent winner and its P2 paired difference is also at least 0.
  - `c0038_refuted_flag` = 1 if W_5.155 = W_5.762 = 0 and that recurs in at least 80% of P1 resamples.
  - `c0046_refuted_flag` = 1 if some budget has at least 2 confirmed winners and the P1 count of at least 2 recurs in at least 80% of P1 resamples.
  - `c0038_supported_flag` = 1 if at least 6 of 20 draws at each budget are confirmed winners (exact lower bound 10% at level 0.9875) with at least 80% reproduction.
- **Item-precision gate:** resample clusters within each task, with the same draw for every configuration and the knapsack, and recompute every difference and every W_b.
- **Replication step.** Only apparent winners are re-scored on P2 (at most 16 configurations in total, chosen by largest P1 difference if more qualify), plus the knapsack on P2 at each budget. If more than 16 are apparent winners, C-0038 is already not refuted. No draw is dropped from the P1 analysis.
- **Secondary (always per task and per budget, with generated tokens and logits):**
  - the distribution of draw-minus-knapsack differences, each draw's memory deficit from b, exact finite-population prevalence bounds from the counted band size;
  - json_kv typology, using the failure definition (failed = first parsed value is not a well-formed UUID, or score 0): `jsonkv_nearmiss_share` = share of failed outputs with a common prefix of at least 8 characters with the gold value and not equal to it; `jsonkv_rival_value_share` = share equal to another record's value parsed from the stored context; degenerate-repetition share. If the context cannot be parsed, report "not assessable" and the C-0043 row is outcome I;
  - on banking77 and clinic150, the decision-token logit margin (chosen label minus runner-up) on items won and lost; first-token top-20 logits for all tasks;
  - for each winner and the nearest miss, the share of net gain from items where the knapsack output is a format failure and the draw's is not. At 50% or more the winner is flagged "format-driven" but still counted.

## Decision rule (outcome → next action)
Rules are checked in order. A failed sanity test, a failed step 0 or a cost stop gives outcome I for both claims. A claim's status changes only if the decision reproduces in at least 80% of resamples; otherwise the counts are recorded as fixed-panel observations. Status changes also need the usual audit.

| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| W = 0 at both budgets on P1, reproduction ≥ 80% | Winners are rarer than 10% at at least one budget at equal memory (prevalence below 13.9% at each, 95%). | C-0038 → refuted. C-0046 unchanged. | A. Escalate to the PI: 40 draws cannot show that no winner exists, so charter §8 is not satisfied by itself. |
| W = 0 at both budgets, reproduction < 80% | Zero on this panel only. | None. | A; new panel for the same locked configurations. |
| Some W ≥ 1, but fewer than 2 confirmed at every budget | Not refuted; may be noise or ties. | C-0038 and C-0046 stay hypothesized; per-budget bounds recorded. | A; a larger replication of the unconfirmed nominees (about 1.1 GPU-h each). |
| At least 2 confirmed winners at some budget, reproduction ≥ 80% | The knapsack is not in a ≤1% tail at that budget. | C-0046 → refuted. | A, then P to propose selectors over the verdict-scored pool (oracle bound first; verdict items never used for selection). |
| At least 6 of 20 confirmed at both budgets, reproduction ≥ 80% | Winners are common. | C-0038 → supported (needs the reviewer at the gate). | A, then P. |
| At least 2 apparent winners but replication unavailable or failed for the task panel | Cannot confirm. | None. | A. |
| Winners flagged format-driven | Scoring artefact for that draw. | The winner still counts; report both. | A. |
| Typology rows | Observational for C-0055, C-0043, C-0079. | No status change. | A. |

Mixed counts apply the C-0038 and C-0046 rows independently.

## Budget
- Max GPU-hours: about 26 for the P1 scoring (43 runs × 0.55 + container overhead 1.4 + smoke 0.2). The replication adds at most about 9 (16 configurations × 0.55), so about 35 in the worst case. No new launches at 40; hard stop at 45, well under the 64 cap. Incomplete at the hard stop is outcome I. Step 0 costs 0 GPU-h.
- Max wall-clock: 48 hours (parallel A100 jobs; the queue is congested).

## Pseudocode
```
step0 (CPU): ls inventory; frame = Frame(...)->frame.json; assert byte formula == get_net_info
             P1 = build_panel(max_m=100, exclude=historical_items); P2 = build_panel(disjoint from P1, new seed for json_kv)
             assert overlap(P1,P2,historical)==0 and sha256(rebuild(P1))==sha256(P1); write hashes
assert toy_band_uniformity() and band_count_matches_exact_int_dp()
for b in (5.155, 5.762):
    bf = BandFrame(frame, bytes(b), delta=53687091, orient="deficit", unit=16384)
    draws[b] = 20 uniform draws w/o replacement, exact-byte rejection at both ends, seed_b
    assert all(b - delta <= bytes(d) <= b for d in draws[b])
smoke(knap:7, m=1); score knap:7, knap:13 and 40 draws + 1 repeat on P1 (3 configs per job)
D1[cfg][task][cluster] = score(cfg) - score(knapsack_b)
W_b = count(mean_task(mean_cluster(D1)) >= 0)                 # apparent winners
nominees = apparent winners (<=16, by largest D1); score nominees + knapsacks on P2 -> D2
confirmed_b = count(nominee with six-task mean D2 >= 0)
bootstrap 2000 resamples of P1 clusters within task (shared across cfgs) -> flags; reproduction = agreement
json_kv typology; per-task, per-budget tables with tokens and top-20 logits
```
