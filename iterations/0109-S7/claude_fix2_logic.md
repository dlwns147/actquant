I've addressed both audit-round-1 issues, but the corrected run of the swapped layouts (job 1719771) has not produced results yet. The engine will resume me when it finishes.

- **Issue 1 (donor score):** fixed in a new probe, `search/tests/rloop/e0028_swap3.py`. Donors are now scored in the same rotated basis the quantizer uses: each token gets the amount it alone widens its own 128-token block's key range, summed over heads and channels. That is the same quantity the exposure metric measures. The donors are frozen in one file, and the first 10 matched items are checked for exposure before the full panel runs.
- **No one-item smoke yet:** the foreground smoke run sat in the queue past the 10-minute tool limit, so I cancelled it before it started. The job's first steps (donors, sanity gate, items 0–9) do the same check.
- **Issue 2 (stale summary page):** fixed. I rebuilt `poc.md` and the prediction figures with the engine's own builder; they now show the kill row as "no data" instead of the old −7-point bound. They will be rebuilt again after the new results.

```exec-report
status: running
gpu_h_used: 5.26
results_dir: experiments/E-0028/results
sanity_test_passed: true
infeasible: false
deviations: ["fix round 2: donor score = per-token contribution to its own 128-token block's max-minus-min key range in the quantizer's Hadamard-rotated basis, summed over KV heads and channels, on FP16-model post-RoPE keys; top 8 per layer by stable sort, shared across heads, frozen in results/rows_v2/donors.jsonl", "exposure checked on items 0-9 (matched across arms) before items 10-99, in the same job", "native-layout rows reused (code path unaffected by the selector)", "foreground one-item smoke job 1719712 cancelled while pending (tool timeout); the chain's first steps cover the same checks", "json_kv items re-implemented in HELMET's json_kv format with a fresh seed", "value bits fixed at 4 for both arms", "S bounds via max-|z| joint item bootstrap; metrics.json stores them as key_lean=[bound], key_rich=[0.0]", "reversal_S_upper95_if_exposed stored as NaN (inapplicable) while exposure < 2", "jobs.jsonl counts cancelled-while-pending jobs 1717622/1717623 at 0.19 GPU-h each"]
changed_files_outside_experiment: ["search/tests/rloop/e0028_swap.py (new)", "search/tests/rloop/e0028_check.py (new)", "search/tests/rloop/e0028_swap2.py (new)", "search/tests/rloop/e0028_expo10.py (new)", "search/tests/rloop/e0028_swap3.py (new)"]
summary: "Fix round 2: donors now chosen by block-range contribution in the quantizer's rotated basis and frozen; poc.md and prediction figures rebuilt (kill row shown as no data); 100-item swapped-layout rerun with first-10 exposure check submitted as job 1719771"
```

~~~brief
**What changed.** The auditor found two more problems with E-0028 (packing-swap reversal screen). The out-of-date summary page is fixed. The corrected run for the other problem is queued and has no results yet.
**What was run.** The first problem was a mismatch between how the run picked which keys to move and how the key quantizer and the exposure metric see keys. The 8 keys to move in each layer are now chosen the same way the quantizer and the exposure metric see them: in the same rotated coordinates and the same 128-token blocks. Each token is ranked by how much it alone widens its own block's key range. The choice is made once from the unquantized model and reused for both allocations (4-bit keys versus 2-bit keys at the same memory) and both layouts (keys moved into or away from the answer's block). The queued job repeats the sanity tests and checks the key-range widening on the first 10 prompts before scoring the other 90. The second problem was the summary page and its prediction figure. They were rebuilt and now show the "no material reversal" kill check as not applicable instead of the old −7-point bound.
**Result.** None yet from the new selection. The current, superseded run gave a key-range widening of 1.074 times, against a required 2 times.
**Checks.** The sanity tests run again inside the queued job before any scoring. A separate one-item test could not start within the time limit, so it was cancelled; the job's first steps cover it.
**Caveats.** All results so far come from earlier ways of choosing which keys to move. Graphics-processor use is about 5.3 of the 10 hours allowed.
~~~