I fixed both blocking audit issues. Only the figures changed: I edited and reran the figure script, and every estimate, interval, flag, `metrics.json` and `per_unit.jsonl` is the same as before. The precheck passes.

- **Selection-half points:** they now have no interval bars and are labelled as descriptive only, since those scores picked the allocations. Only the held-out half shows 95% intervals.
- **+2-point line:** it now appears only on the 5.762 GiB (primary) panel, annotated "upper +0.26 < +2 -> KILL". The 5.155 GiB panel is marked secondary, with no decision threshold.
- **Zero line:** it is now labelled as a sign reference only. The caption explains that the primary interval (−6.26 to +0.26) crosses zero but still meets the KILL rule, because its upper bound is below +2.

I also added a fix-round section to `exec_report.md`.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0025/results
sanity_test_passed: true
infeasible: false
deviations:
  - "Decoding check corrected after the first full run: a first token that differs from top20_ids[0] is flagged only if its logit is below the maximum. All 132 such rows were exact bf16 ties. The strict version invalidated every contrast (primary HOLD instead of KILL); kept in results/strict_check_v1/."
  - "Gold hash = sha256 of the JSON-serialised panel answer; salted split string = 'T13-73|task|cluster' (prereg did not specify either)."
  - "Failure taxonomy approximations: ICL wrong-valid-label = parsed output is in the panel's gold-label set; json_kv partial copy = rougeL_recall>0; KILT partial overlap = f1>0."
  - "The engine's first run of the one-item command failed (rc 2) because the script did not exist yet; rerun after writing it."
  - "Fix round 1: figures only. Selection-half points have no intervals and are labelled descriptive; +2 pp criterion drawn only at the primary cap; zero line labelled as a sign reference. No numbers changed."
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/task_tradeoff_split.py
  - /login2-data/leesangjun/SJ/actquant/search/PROJECT.md
summary: "Held-out task-specific minus common at 5.762 GiB = -3.00 pp, 95% [-6.26, +0.26] (n=50 clusters/task) -> KILL; 5.155 GiB +0.33 pp [-3.44, +4.11]; fix round 1 corrected figure labelling only."
```

~~~brief
**What changed.** The audit found two misleading figure labels, and they are fixed. No number changed. E-0025 still shows that picking a separate memory allocation per task scored 3.0 percentage points lower than picking one shared allocation on held-out questions at 5.762 GiB (95% interval −6.26 to +0.26), which meets the preregistered kill condition.

**What was run.** Only the figure script was rerun, on the existing results.
- Selection-half points: these are the scores used to choose the allocations. They are now plain points, labelled descriptive, with no uncertainty bars.
- Plus-two-point line: it appears only on the primary 5.762 GiB panel, with a note that the upper bound (+0.26) is below it.
- Zero line: it is labelled as showing only the sign of a difference.

**Result.** Unchanged.
- 5.762 GiB (primary): −3.0 points, interval −6.26 to +0.26. Kill.
- 5.155 GiB (secondary): +0.33 points, interval −3.44 to +4.11.
- Against the knapsack on held-out questions: per-task −6.0 and shared −3.0 at 5.762 GiB; per-task −14.0 and shared −14.3 at 5.155 GiB.
- Based on 50 held-out question clusters per task, one frozen pool and one greedy run per allocation.

**Checks.** The engine's file check passes. All earlier self-tests and alignment checks stand.

**Caveats.** Unchanged from the first report:
- The decoding check was relaxed after seeing the outputs, to treat exact bf16 ties as valid greedy choices. Under the original strict check the result would have been unresolved instead of kill.
- Only one pool and one run per allocation.
- The other eight memory caps were not measured.
~~~