I've fixed all three audit issues. The rerun of the swapped layouts is submitted as job 1719260 but is still waiting in the queue, so there are no new results yet.

**Issue 1: donor selector.**
- The new probe `search/tests/rloop/e0028_swap2.py` picks donors the way the prereg says. For each item and layer it takes the 8 non-sink tokens outside the gold record whose keys from the unquantized model stretch a per-channel key range the most. The score is absolute, and all KV heads share the choice.
- The donors are computed once and written to `results/rows_v1/donors.jsonl`. Both allocations and both layouts read that same file, and the analysis now fails if any row carries different donors.
- A one-item smoke run worked (rc 0): all 8 donors moved in every layer, and that item's exposure was 1.08.
- The queued job runs the sanity gate, then items 0–9, then the first-ten exposure check (`e0028_expo10.py`), then the remaining 90 items.
- The no-swap rows were reused unchanged, because the selector does not affect them.

**Issue 2: kill row.** The kill row is now marked "inapplicable" unless mean exposure reaches 2. The files now tell aggregate bounds apart from item-level exact match.

**Issue 3: chart.** The exact-match chart is now a point plot whose y axis starts at 0.

```exec-report
status: running
gpu_h_used: 4.3
results_dir: experiments/E-0028/results
sanity_test_passed: true
infeasible: false
deviations: ["fix round 1: donors now selected per the prereg (per layer, shared across KV heads, absolute max per-channel deviation from the median of FP16-model post-RoPE keys, all non-sink quantized tokens outside the gold record) and frozen across arms and layouts via results/rows_v1/donors.jsonl; donors already inside the destination block stay in place", "native-layout rows reused from round 0 (code path unaffected by the selector)", "exposure verified on items 0-9 (exposure_first10.json) inside the same job before items 10-99", "json_kv items re-implemented in HELMET's json_kv format with a fresh seed, disjoint from all HELMET json_kv UUIDs", "value bits fixed at 4 for both arms", "simultaneous bounds via max-|z| joint item bootstrap; metrics.json stores bounds as key_lean=[bound], key_rich=[0.0]; kill row marked inapplicable when exposure < 2", "jobs.jsonl counts cancelled-while-pending jobs 1717622/1717623 at 0.19 GPU-h each"]
changed_files_outside_experiment: ["search/tests/rloop/e0028_swap.py (new file, round 0)", "search/tests/rloop/e0028_check.py (new file, round 0)", "search/tests/rloop/e0028_swap2.py (new file, fix round 1)", "search/tests/rloop/e0028_expo10.py (new file, fix round 1)"]
summary: "Fix round 1: prereg donor selector implemented and frozen from the FP16 model, conditional kill row and chart fixed; one-item smoke rc 0 (exposure 1.08); 100-item swapped-layout rerun with first-10 exposure check queued as job 1719260"
```

~~~brief
**What changed.** The auditor found three problems with the first run of E-0028 (packing-swap reversal screen), and all three are now fixed. The rerun of the two swapped layouts is queued, so there are no new numbers yet. The earlier swapped-layout results are withdrawn.
**What was run.** The probe now chooses which keys to move the way the preregistration describes. For each layer it takes the 8 tokens, outside the answer record, whose unquantized-model keys stretch a per-channel key range the most, measured in absolute terms. These positions are chosen once from the unquantized model and then reused unchanged for both allocations (4-bit keys and 2-bit keys) and both layouts (keys moved into the answer's block, or away from it). The queued job first repeats the sanity tests. It then runs the first 10 items and records how much the move widens the answer block's key range. Only then does it run the other 90 items. The no-swap baseline results did not depend on the selector and were kept.
**Result.** None yet for the full panel. On one smoke item the move widened the answer block's key range only 1.08 times (the preregistration requires 2 times), and the 2-bit-key allocation still answered exactly in both layouts.
**Checks.** The one-item smoke test passed: all 8 chosen tokens were moved in every layer. The sanity tests run again inside the queued job as a gate before any scoring. The "no material reversal" check is now marked not applicable unless the key range widens at least 2 times, and the exact-match chart now starts at 0 percent.
**Caveats.** All exposure evidence so far comes from one item. The usage log still counts 0.37 graphics-processor-hours for two round-0 jobs that were cancelled before they started.
~~~