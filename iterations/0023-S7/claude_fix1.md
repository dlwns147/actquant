I fixed all four blocking audit issues on E-0010 and reran the analysis. Both registered results are unchanged: 2 of 2 target budgets have a panel-difference interval covering zero, and 0 memory configurations qualify. However, I've now marked whether the knapsack actually fits its memory budget as **unresolved**. All known-answer checks passed, and the run used 0 GPU-hours.

## What was fixed

**1. Duplicate rows (C-0036 analysis).**
- **What the repeats are.** All 328 repeated-prompt groups (608 extra rows) are separate dataset items with their own index. Within each arm they produce identical outputs and scores.
- **The official rule keeps every row.** The HELMET scorer averages over all rows; all 200 checked `result.json` scores equal the all-rows mean.
- **The charter's published contrasts deduplicate.** −1.31 / +0.87 / −0.74 / +1.06 reproduce only with deduplication by prompt hash, which `tests/analysis/power_read.py:14` does.
- **Both rules now run.** The script uses the same bootstrap draws for both:
  - The official all-rows rule is the primary result, with repeats kept inside their question cluster.
  - The deduplicated rule serves as the known-answer replay and a sensitivity check.

**2. Memory eligibility (C-0037).**
- **No rounding uncertainty.** The original caps are recoverable: `twin/qwen3_finals.py:41` selects with `memory_GiB <= float(budget)`. So the cap is exactly the 3-decimal value × 2^30 bytes.
- **The answer depends on the accounting.** The two target knapsack configurations are within the cap under the project formula and under the recount that stores only the rotary `inv_freq`. They are over under the recount with the rotary table, and further over with KIVI's whole-codes-per-word packing.
- **None of the accountings matches the runtime**, so eligibility stays unresolved:
  - weights are not packed at runtime (`packing=False`);
  - KIVI rounds the attention sink up to 128 tokens;
  - transformers 4.51.3 stores only `inv_freq`, not a rotary table.

**3. Scheduler logs.** The round-0 logs were on disk but hidden by the repository's `*.log` ignore rule. Every log now also has a `.log.txt` copy. The measured run was repeated as job 1702478, and `results/full/scheduler_link.json` checks the chain from job id to container id to the manifest's run nonce.

**4. Figure caption.** The memory figure's caption now names the 6.368 GiB exception (about 97 MiB below the cap) and labels each of the four accountings shown.

I also handled the non-blocking audit items: the zero-difference check now runs through the production path with a hand-counted positive control (−50), and the known-answer gate covers the TREC accuracies.

## Files changed outside the experiment directory
- `search/tests/rloop/e0010_panel_memory.py` was modified; the diff is in `results/external_script_r0_to_r1.diff`.
- `search/PROJECT.md` gained one dated pointer line for this round.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0010/results
sanity_test_passed: true
deviations:
  - "HELMET-200 exists only at 4.548/5.155/5.357/5.762 GiB; the other six budgets use HELMET-50 (the descriptive ten-budget sign count mixes panel sizes; targets unaffected)."
  - "Published known-answer contrasts were produced with prompt-hash deduplication (tests/analysis/power_read.py); the replay gate uses that rule, while the primary metric uses the official all-rows rule with repeated prompts kept inside their query cluster; both are reported."
  - "The knapsack has no stored memory value; the project formula (utils/func.py compute_memory) is its reference accounting."
  - "Target knapsack memory eligibility is unresolved: feasible under the project formula and the inv_freq-only recount, over the cap by 1,974,882 B (5.155) and 1,251,803 B (5.762) under the rotary-cache recount; runtime weights are unpacked, so no recount matches deployment. The registered count (0) is conditional."
  - "T09 auxiliaries (FP16 exclusive wins, stop-position diagnostic) are inconclusive: no FP16 HELMET-200/LongBench-16K outputs and no stop records are archived."
changed_files_outside_experiment:
  - search/tests/rloop/e0010_panel_memory.py
  - search/PROJECT.md
summary: "Round 1 (all rows kept, paired by row id): panel-difference 95% interval covers 0 at 5.155 (-0.006 [-1.433,+1.415]) and 5.762 (-0.286 [-1.328,+0.756]) -> 2/2; 0 configurations exceed 0.5% of budget; target knapsack eligibility unresolved (depends on rotary/packing convention)."
```

~~~brief
**What changed.** E-0010 (re-scoring archived answers under two benchmark weightings, plus a memory recount) passed through an audit-fix round. Keeping every archived benchmark row, instead of one row per distinct prompt, leaves both registered results unchanged. Whether the knapsack actually fits its memory budget is now explicitly "we don't know yet".

**What was run.** This was a CPU-only re-analysis of stored answers; no model was run. It compares the knapsack against the `s0le` pick, our lowest-J search pick (J = token-averaged divergence from FP16 on 16 gov_report documents), at ten memory budgets. The comparison uses two weightings: the official eight-family macro score and an equal-weight six-task macro over the tasks that still have fresh items. Intervals come from 30,000 bootstrap resamples of question clusters (3 numerical seeds × 10,000; these are not independent model runs).

For memory, every configuration was recounted in bytes under four accountings:
- the project formula;
- an independent recount that stores the rotary-position table;
- the same recount storing only the small rotary frequency vector;
- that version again with the KV-cache packing actually used by the KIVI kernels.

**Result.**
- **Weighting change (claim C-0036, historical panel portability).** The prereg predicted that the interval for "six-task minus eight-family" would cover zero at both target budgets, and it does at both: −0.01 points [−1.43, +1.42] at 5.155 GiB and −0.29 [−1.33, +0.76] at 5.762 GiB. The knapsack-minus-`s0le` contrast is +0.84 and +1.04 points on the eight-family macro, and +0.83 and +0.75 on the six-task macro.
- **Memory miscounting (claim C-0037).** The prereg predicted at least one memory-accounting error above 0.5% of the budget that changes feasibility or ordering. None was found: the largest error at the targets is 0.33% of the budget. The knapsack uses more memory than `s0le` at both targets under every accounting.
- **Eligibility.** Under the project formula the knapsack sits 13–15 KB below its cap at both targets. Under the recount that includes the rotary table it is 1.3–2.0 MB over, and with the KIVI packing it is 6.6–20.7 MB over (`s0le` is then also over at 5.762 GiB). Under the frequency-only recount it is about 9 MB under.

**Checks.**
- **Known answers.** All passed: the four published contrasts (−1.31, +0.87, −0.74, +1.06 points), the TREC coarse accuracies (knapsack 0.789, FP16 0.680), the byte-count fixtures and the zero-difference check with a positive control.
- **Deviation: duplicate rows.** The published contrasts turn out to have been computed with one row per distinct prompt. The official benchmark scorer keeps all rows, and on TREC 25–48 of 200 rows repeat a prompt. The primary result now uses the official rule; the old rule is reported beside it and gives nearly the same numbers.
- **Deviation: missing archives.** Six non-target budgets have only the 50-item HELMET archive. Two auxiliary analyses (FP16 exclusive wins, and whether answers stopped or were cut off) could not run, because the needed outputs are not archived.

**Caveats.**
- **Memory eligibility.** It is unresolved because the evaluation runtime simulates weight quantization rather than storing packed weights. None of the four accountings therefore matches what is physically stored. The cheapest way to find out is to measure the peak memory of one quantized 16K-token forward pass for both target knapsack configurations, on the same GPU type.
- **Wide six-task intervals.** The six-task intervals are wide (about ±1.5 points), so "covers zero" at the targets does not establish that the two weightings agree.
~~~