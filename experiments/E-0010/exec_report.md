# E-0010 execution report (audit-fix round 2): historical panel portability (C-0036) and memory eligibility recount (C-0037)

**Summary.** We re-scored the archived verdict answers of the knapsack and `s0le` arms (Qwen3-8B, 16K context) twice: under the official eight-family macro and under an equal-weight six-task macro. We also recounted every comparator's memory in integer bytes. This round fixes the four blocking audit issues, the most important being that every archived row is now kept and paired by dataset row id. At both target budgets (5.155 and 5.762 GiB), the 95% interval for "six-task minus eight-family" still covers zero; the registered count is unchanged at 2.

The registered memory count is also unchanged at 0 qualifying discrepancies: every discrepancy is below 0.5% of the budget. However, whether the target knapsack configurations are actually within budget is **unresolved**. It depends on a storage convention that no available accounting can settle, because weights are not packed at runtime. All known-answer checks passed. This report states facts only; interpretation happens in S8.

## Question
- **C-0036 (historical panel portability).** Does the knapsack-minus-`s0le` contrast survive moving from the official eight-family panel to the six-task panel that still has fresh items?
- **C-0037 (memory accounting changes the comparison).** Does a memory-accounting error larger than 0.5% of the budget make a comparator infeasible, or reverse which arm uses more memory?

## What changed in round 2 (figure fix only)
The single blocking issue raised by the audit of the round-1 outputs (`audit_feedback.md`) was that the memory figure (`results/figures/memory_slack.png`) plotted only two of the four accountings for `s0le`, hiding that the KIVI word-packing accounting puts `s0le` itself over the cap at the 5.762 GiB target (by 5,296,603 bytes).
- **Fix.** `code/figs.py` now draws two aligned panels with shared axes, the knapsack on the left and `s0le` on the right, each with all four accountings in the same colours and line styles. Target budgets are shaded, and the 5.762 GiB KIVI-word excess is annotated in both panels (knapsack +20,660,443 bytes, `s0le` +5,296,603 bytes).
- **Caption.** The `results/figures.yaml` entry now names this shared cap violation, lists every clipped point, and describes the `s0le` curves (over the cap under KIVI word packing at 4.953, 5.762, 5.964 and 6.165 GiB; over under the rotary-cache recount only at 4.548 GiB).
- **What was rerun.** Only `python3 code/figs.py` (plotting from the unchanged round-1 raw outputs in `results/full/`; CPU, seconds, not a scheduler job). No experiment job was rerun, and no number in this report changed.

## What changed in round 1 relative to round 0 (blocking issues from the audit of round 0)
1. **Duplicate prompts are now kept (blocking issue 4).** The round-0 loader kept one row per prompt hash. HELMET TREC coarse has 200 rows but only 175 distinct prompts, and TREC fine has 200 rows and 152 distinct prompts (48 of 50 at the HELMET-50 budgets).
   - **What the repeats are.** All 328 repeated-prompt groups (608 extra rows over both arms and ten budgets) are distinct dataset items, each with its own item index `i`, written in the same run. Within each arm, every repeat has an identical output and score (`results/full/duplicates.json`).
   - **The official rule keeps every row.** `search/utils/helmet.py` (`pred_helmet`) scores a task as the mean over all rows, with no deduplication. All 200 checked HELMET `result.json` task scores equal the all-rows mean.
   - **The published contrasts came from the deduplicated rule.** The charter's values (−1.31 / +0.87 / −0.74 / +1.06) reproduce only under prompt-hash deduplication. They were computed by `search/tests/analysis/power_read.py` (line 14), which builds a dict keyed by `input_sha256`.
   - **What the script now does.** It runs both rules through the same bootstrap, with the same count vectors.
     - **`all` (primary):** every row is kept and paired across arms by row id (HELMET `i`, LongBench `_id`). Repeats share their question cluster, so they are resampled together.
     - **`dedup` (published replay):** one row per prompt hash. It serves as the known-answer replay and as a sensitivity check.
   - **Pairing is clean.** Paired row ids agree on prompt hash in every case; there are no unmatched rows and no hash mismatches.
2. **Memory eligibility is marked unresolved, and the original caps were recovered (blocking issue 2).** Details are in "Memory recount" below.
3. **Scheduler logs are restored and linked (blocking issue 3).** The round-0 logs (jobs 1701618, 1701650, 1701676) were on disk but excluded by the repository rule `*.log` in `/login2-data/leesangjun/SJ/actquant/.gitignore`.
   - Every log in `results/jobs/` now also has a `.log.txt` copy.
   - The measured run was repeated as job 1702478. Its manifest carries a `run_nonce`, and `results/full/scheduler_link.json` checks the chain: the job id in the log matches `jobs.jsonl`, the container id in the log equals the manifest `host`, and the nonce appears in the log.
   - `slurm_job_id` in the manifest is still null, because `sbatch/actquant/cpu_job.sh` does not export `SLURM_JOB_ID` into the docker container.
4. **The memory figure caption is corrected (blocking issue 1).** It now names the exception at 6.368 GiB and labels each plotted accounting.

The non-blocking audit items were also addressed:
- **Identical-weight check.** It now runs through the production paired-panel function, and a hand-counted positive control (expected −50) is added.
- **Eligibility loss.** It now counts only a configuration that is feasible before the recount and infeasible after it.
- **Known-answer gate.** It now covers the TREC accuracies as well as the contrasts.
- **Budget labels.** The charter labels 5.560 and 6.166 GiB correspond to archive strings 5.559 and 6.165 (`twin/qwen3_finals.py` writes `f"{x:.3f}"`).
- **Stop classifier.** It is explicitly not used for score attribution.
- **External changes.** The diff of the external script is saved.

## What was run
- **Script.** `code/e0010_panel_memory.py` is a byte-identical copy of `search/tests/rloop/e0010_panel_memory.py`, sha256 `1cd51d3a…3ab779`, matching the run manifest. The figure script is `code/figs.py`.
- **Commands.** Both were run from the repository root through the job wrapper on the CPU partition (0 GPUs, Slurm record in `results/jobs.jsonl`):
  - Smoke test, NR = 200 replicates, job 1702468, rc 0, 64 s:
    `python -m rloop --root … job --exp E-0010 --gpus 0 --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "E10_NR=200 python3 -u tests/rloop/e0010_panel_memory.py <results/smoke_r1>"`
  - Full run, job 1702478, rc 0, 262 s: the same command without `E10_NR`, writing to `<results/full>`.
  - Figures: `python3 code/figs.py` (from `experiments/E-0010`).
  - An earlier round-1 smoke attempt (job 1702426, rc 3) aborted at the known-answer gate. That is what revealed the dedup/all-rows difference above.
- **Environment.** The actquant docker image on `cpu-max10`, with Python 3 and numpy.
- **Inputs (read only).**
  - `s0le` = `save/awq_table/2611231600_Qwen3-8B_…_s0le`, arch indices 0–9.
  - knapsack = `…/2611101700_Qwen3-8B_…_finals`, odd arch indices 1–19.
  - Verdict answers come from `m_helmet200_a100` at 4.548, 5.155, 5.357 and 5.762 GiB, or from `m_helmet50_a100` at the other budgets, together with `m_lb16k_a100`.
  - The query cluster map comes from E-0001. The TREC renaming-probe outputs come from `save/rename/`.
- **Panels.**
  - Eight-family: each family gets 1/8, split equally among its tasks.
  - Six-task: `json_kv`, `kilt_nq`, `kilt_triviaqa`, `kilt_hotpotqa`, `banking77` and `clinic150`, each weighted 1/6.
- **Resampling.**
  - Units are 3,840 unique query clusters, stratified by the set of tasks each cluster appears in.
  - Each replicate draws one count vector and applies it to both arms, both panels, all ten budgets and both pairing rules.
  - Seeds 17, 31 and 53 each give 10,000 replicates, and the intervals pool all three. The seeds are numerical stability checks, not independent model runs.
- **Memory recount.** The convention definitions are the same as in round 0, plus one new variant:
  - **Rotary-cache convention:** includes the project formula's 40,960 × 128 fp16 rotary table.
  - **inv_freq-only convention:** stores only the rotary `inv_freq` buffer.
  - **KIVI-word (new):** inv_freq-only, with KV codes packed 32//bits per int32 word as in `quant/kivi_utils/new_pack.py`.

## Known-answer and sanity tests (all passed)
| Check | Expected | Observed |
|---|---|---|
| Published contrasts at 4.548 / 5.155 / 5.357 / 5.762 GiB (dedup rule, as published) | −1.31 / +0.87 / −0.74 / +1.06 | −1.3096 / +0.8673 / −0.7439 / +1.0555 |
| Same contrasts under the official all-rows rule (descriptive) | — | −1.2975 / +0.8393 / −0.7404 / +1.0357 |
| TREC coarse identity accuracy, knapsack (5.155 and 5.762) | 0.789 | 0.7886 at both (n = 175) |
| TREC coarse identity accuracy, FP16 | 0.680 | 0.6800 (n = 175) |
| Identical weights through the production path give zero difference | every replicate | yes (60,000 replicates at each budget) |
| Positive control: hand-counted panel difference | −50 | −50 |
| Packed 4-bit codes: 7 / 33 codes | 4 B / 20 B | 4 / 20 |
| KIVI word packing: 10 / 11 3-bit codes | 4 B / 8 B | 4 / 8 |
| Partial group of 200 values at group size 128: metadata bytes | 8 B | 8 |
| Padded mask: 3 heads × 40 channels | 24 B | 24 |
| One-byte boundary: fixture qualifies at its byte count and fails one byte below | yes / no | yes / no |
| Official HELMET task scores equal the all-rows mean | 200 / 200 | 200 / 200 |

## Deviations from the prereg
1. **HELMET-200 exists at only four budgets.** The other six budgets use HELMET-50 together with LongBench-16K.
   - The two targets are unaffected.
   - The ten-budget sign count, which is descriptive only, mixes the two HELMET sizes.
2. **The pairing rule differs from the published one.** The registered known answers were produced with prompt-hash deduplication (`power_read.py`), while the official scorer keeps every row. The replay gate uses the published rule. The primary metric uses the official all-rows rule with repeats inside their cluster, as the prereg's "preserving repeats" requires. Both are reported.
3. **The knapsack has no stored memory value**, so the project formula serves as its reference accounting.
4. **Auxiliary T09 analyses are inconclusive.**
   - FP16 exclusive-win counts were not computed, because no FP16 HELMET-200 or LongBench-16K outputs are archived.
   - The stop diagnostic is unresolved, because the stored rows have no stop record. All 200 `json_kv` rows of both arms at both targets have 100 generated tokens.
5. **Memory eligibility is unresolved** (see below). The registered count is reported, but the prereg's resolution of C-0037 is not reached.

## Results

### Primary metrics
| Metric | Prereg prediction | Observed (primary, all-rows rule) | Dedup rule (sensitivity) |
|---|---|---|---|
| Target budgets whose paired 95% panel-difference interval covers 0 (C-0036) | above 1 (= 2) | **2** | 2 |
| Configurations with a discrepancy above 0.5% of budget that cause an eligibility loss or an order reversal (C-0037) | above 0 | **0**, conditional; eligibility itself unresolved | — |

### Contrasts
Contrasts are knapsack minus `s0le`, in macro-score points, under the primary all-rows rule. Brackets are pooled 95% joint cluster intervals (3 seeds × 10,000 replicates).

| Budget (GiB) | Eight-family | Six-task | Six minus eight | Covers 0 | Same sign |
|---|---|---|---|---|---|
| 4.548 | −1.297 [−2.631, +0.029] | −0.333 [−2.767, +2.089] | +0.964 [−0.979, +2.911] | yes | yes |
| 4.750* | +0.730 [−1.114, +2.606] | +1.333 [−2.693, +5.393] | +0.603 [−2.604, +3.806] | yes | yes |
| 4.953* | +0.263 [−1.107, +1.597] | −2.667 [−6.214, +0.746] | −2.929 [−5.983, +0.014] | yes | no |
| **5.155** | +0.839 [+0.033, +1.626] | +0.833 [−0.683, +2.367] | −0.006 [−1.433, +1.415] | yes | yes |
| 5.357 | −0.740 [−1.477, −0.024] | +0.333 [−0.832, +1.505] | +1.074 [−0.087, +2.249] | yes | no |
| 5.559* | −0.091 [−1.088, +0.894] | +0.667 [−1.551, +2.989] | +0.758 [−1.257, +2.843] | yes | no |
| **5.762** | +1.036 [+0.376, +1.709] | +0.750 [−0.327, +1.835] | −0.286 [−1.328, +0.756] | yes | yes |
| 5.964* | +0.607 [−0.345, +1.593] | 0.000 [−2.432, +2.432] | −0.607 [−2.771, +1.548] | yes | no (six-task = 0) |
| 6.165* | −0.602 [−1.543, +0.228] | +1.000 [−0.370, +2.570] | +1.602 [+0.217, +3.150] | **no** | no |
| 6.368* | +0.031 [−0.596, +0.715] | 0.000 [0.000, 0.000] | −0.031 [−0.715, +0.596] | yes | no (six-task = 0) |

\* HELMET-50 + LongBench-16K.

- **Sign matches.** The descriptive ten-budget sign-match count is 4 of 10.
- **Dedup rule at the targets.** The six-minus-eight differences are −0.034 [−1.457, +1.384] at 5.155 and −0.306 [−1.345, +0.742] at 5.762. Full results are in `results/full/panel_results_dedup.json`.
- **Seed stability.** The per-seed intervals of the primary difference agree to within 0.04 points. At 5.155 the lower end ranges from −1.42 to −1.45 and the upper end from +1.39 to +1.42; at 5.762 they range from −1.31 to −1.34 and from +0.75 to +0.77.
- **The pairing rule changes only the eight-family contrast.** The six-task contrast is identical under both rules, because the six tasks contain no repeated prompts.

### `json_kv` contribution (all-rows rule)
The full per-task tables are in `results/full/per_task.csv` and `per_task_dedup.csv`.

| Budget (GiB) | `json_kv` contribution, eight-family | `json_kv` contribution, six-task | Remainder, eight-family | Remainder, six-task |
|---|---|---|---|---|
| 4.548 | +2.375 | +3.167 | −3.672 | −3.500 |
| 5.155 | −0.125 | −0.167 | +0.964 | +1.000 |
| 5.762 | −0.062 | −0.083 | +1.098 | +0.833 |

### Memory recount at the targets
- **Where the cap comes from.** The budgets are the strings `f"{a + p*(b-a):.3f}"` (`twin/qwen3_finals.py` line 28). The knapsack is selected with `TOT <= float(bb)` in GiB (line 41). So the cap is exactly float(budget) × 2^30 bytes, and the integer `budget_bytes` = floor of that value is an exact feasibility threshold.
- **No rounding uncertainty.** The ±0.5 MiB rounding uncertainty stated in round 0 does not exist.
- **Notation.** "Over" means bytes above the cap.

| Arm @ budget | Cap (bytes) | Project formula | Rotary-cache recount | inv_freq-only recount | KIVI-word recount |
|---|---|---|---|---|---|
| s0le @ 5.155 | 5,535,139,102 | 5,530,530,720 (4.6 MB under) | 5,533,229,056 (under) | 5,522,743,552 (under) | 5,534,635,264 (under, by 0.50 MB) |
| knapsack @ 5.155 | 5,535,139,102 | 5,535,126,336 (12,766 B under) | 5,537,113,984 (**over by 1,974,882 B**) | 5,526,628,480 (under) | 5,541,766,784 (**over by 6,627,682 B**) |
| s0le @ 5.762 | 6,186,900,389 | 6,182,513,760 (4.4 MB under) | 6,183,722,112 (under) | 6,173,236,608 (under) | 6,192,196,992 (**over by 5,296,603 B**) |
| knapsack @ 5.762 | 6,186,900,389 | 6,186,885,792 (14,597 B under) | 6,188,152,192 (**over by 1,251,803 B**) | 6,177,666,688 (under) | 6,207,560,832 (**over by 20,660,443 B**) |

- **Discrepancy sizes.** Measured against the project formula, the largest target discrepancy is 0.049% of the budget under the rotary-cache recount, 0.154% under inv_freq-only and 0.334% under KIVI-word. All are below the 0.5% threshold, so the registered count is 0 under every convention. Over all 20 configurations the maxima are 0.121%, 0.173% and 0.386%.
- **Ordering.** The knapsack uses more memory than `s0le` at both targets under every accounting: +4.60 / +3.88 / +3.88 / +7.13 MB at 5.155 and +4.37 / +4.43 / +4.43 / +15.36 MB at 5.762. Across the ten budgets, the ordering reverses only at 4.548 GiB, a non-target budget.
- **Eligibility is unresolved.** Both target knapsack configurations are within the cap under the accounting the selection used and under the inv_freq-only recount. They are over the cap under the rotary-cache recount, and further over under KIVI word packing, which also puts `s0le` over at 5.762. Each excess is larger than a 1-byte boundary, and the cap has no rounding uncertainty. The following runtime layout facts were checked in code:
  - **Weights are not packed at runtime.** `search/model/replace.py` passes `packing=False`, so evaluation uses simulated quantization in fp16. There is no deployed weight layout to verify against, so a physical-byte eligibility for weights is undefined.
  - **KIVI packs whole codes per word.** It stores 32//bits codes per int32 word: 10 per word at 3 bits, wasting 2 bits per word. The dense-bit recount understates this; the KIVI-word variant models it.
  - **The KIVI sink and residual differ from every accounting.** The sink is rounded up to a multiple of `residual_length` (`model/KIVICache.py` `_sink_len`: 8 → 128 tokens), and the K residual is T mod `residual_length`. No accounting here models either.
  - **The rotary table is not stored at runtime.** transformers 4.51.3 `Qwen3RotaryEmbedding` registers only `inv_freq` (non-persistent) and computes cos and sin each forward pass. The project formula's rotary table therefore has no runtime counterpart.

## Raw outputs (`results/full/`, round 1)
- **Panel results:** `panel_results.json` and `panel_summary.json` (primary), `panel_results_dedup.json` and `panel_summary_dedup.json`, and `reps_<budget>[_dedup].npz` with every replicate.
- **Per-task results:** `per_task[_dedup].csv` and `contributions[_dedup].json`.
- **Memory:** `memory.csv` (all four accountings, caps and slacks for 20 configurations), `memory_recount.json` (byte breakdowns), and `memory_summary.json` (eligibility per convention, cap source and runtime layout facts).
- **Inventories and checks:** `duplicates.json`, `inventory.json` (per arm, budget and task, including the official-score checks), `pairing.json`, `units.json`, `known_answers.json`, `fixtures.json`, `auxiliary.json`, `run_manifest.json`, `scheduler_link.json` and `log.txt`.
- **Other result files:**
  - Round-0 outputs are in `results/full_r0/`, and the round-1 smoke-run outputs are in `results/smoke_r1/`.
  - `results/metrics.json` copies `results/full/metrics.json`.
  - `results/external_script_r0_to_r1.diff` holds the diff of the external script.

## Caveats (factual)
- **The six-task panel is noisier.** Its intervals are wider than the eight-family panel's, and the six-task contrast at 6.368 GiB is exactly 0 in every replicate.
- **No accounting matches the runtime.** Eligibility of the target knapsack configurations depends on which accounting defines "memory", and none of the four matches the runtime layout.
- **T09 auxiliaries are missing.** The prereg's T09 auxiliary analyses remain inconclusive for lack of archived evidence.

## Files changed outside the experiment directory
- `search/tests/rloop/e0010_panel_memory.py` was new in round 0 and modified in round 1. The diff is in `results/external_script_r0_to_r1.diff`.
- `search/PROJECT.md` has two dated pointer lines appended, one in round 0 and one in round 1, as the directives require.
