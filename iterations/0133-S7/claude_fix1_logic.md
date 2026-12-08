I've rewritten the donor selection to look at what each swap does to the answer block, and the rerun is submitted as job 1720662; there are no results yet. In the old selection, the 1.068× exposure from round 2 can't rule out bigger outliers, so this run checks whether targeting the answer block directly changes that.

The new probe, `search/tests/rloop/e0028_swap4.py`, picks the 8 tokens for each layer one at a time. Each pick is the token that most widens the answer block's key range once it replaces the next filler slot. Widening is measured in the same rotated coordinates the quantizer uses. The picks are made once from the unquantized model and reused for both allocations and both layouts.

I didn't run a separate one-item smoke test this round; the job's first steps cover it. It repeats the sanity tests and checks exposure on the first 10 matched items, then scores the other 90. The analysis will also fail if the swap overwrote different filler slots than the selection assumed. Results will go to `results/rows_v3/`.

```exec-report
status: running
gpu_h_used: 7.03
results_dir: experiments/E-0028/results
sanity_test_passed: true
infeasible: false
deviations: ["fix round 3: destination-aware donors — greedy per layer, each pick maximizing the marginal gain of the rotated answer-block max-minus-min range (summed over KV heads and channels) after replacing the next filler slot; candidates = non-sink quantized tokens outside the gold record and outside the answer block; frozen in results/rows_v3/donors.jsonl with predicted ranges", "exposure checked on items 0-9 matched across arms before items 10-99, in the same job", "native-layout rows reused (code path unaffected by the selector)", "json_kv items re-implemented in HELMET's json_kv format with a fresh seed", "value bits fixed at 4 for both arms", "S bounds via max-|z| joint item bootstrap; metrics.json stores them as key_lean=[bound], key_rich=[0.0]", "reversal_S_upper95_if_exposed stored as NaN (inapplicable) while exposure < 2", "jobs.jsonl counts cancelled-while-pending jobs 1717622/1717623/1719712 that never ran on a GPU"]
changed_files_outside_experiment: ["search/tests/rloop/e0028_swap.py (new)", "search/tests/rloop/e0028_check.py (new)", "search/tests/rloop/e0028_swap2.py (new)", "search/tests/rloop/e0028_expo10.py (new)", "search/tests/rloop/e0028_swap3.py (new)", "search/tests/rloop/e0028_swap4.py (new)"]
summary: "Fix round 3: destination-aware greedy donor selection (marginal answer-block range gain in the quantizer's rotated basis) implemented and frozen; 100-item swapped-layout rerun with first-10 exposure check submitted as job 1720662"
```

~~~brief
**What changed.** The keys to move in E-0028 (packing-swap reversal screen) are now chosen for what they do to the answer's block. A rerun with this choice is queued and has no results yet.
**What was run.** The auditor pointed out that the previous choice ranked tokens by how much they widened their own block, not the answer's block. The new rule works on each layer separately. It picks 8 tokens one at a time, and each pick is the one that most widens the answer block's key range once it takes the next filler slot there. The range is measured in the same rotated coordinates the quantizer uses. The choice is made once from the unquantized model and reused for both allocations (4-bit keys versus 2-bit keys at the same memory) and both layouts. The queued job repeats the sanity tests and checks the widening on the first 10 matched prompts before scoring the other 90.
**Result.** None yet from this selection. The previous selection widened the answer block's key range 1.068 times on average, against a required 2 times.
**Checks.** The sanity tests run again inside the queued job before any scoring. The analysis will also check that the frozen choice was used and that the swap replaced exactly the filler slots the selection assumed.
**Caveats.** Graphics-processor use so far is 7.0 of the 10 hours allowed. This rerun should add about 1.6 hours, which leaves little room for another full rerun under the cap.
~~~