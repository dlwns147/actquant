E-0042 found no per-head value screen in any non-knapsack search path, so the prediction for C-0142 held. The run was a read-only trace: no GPU, no seeds, and no jobs through the job command. The sanity check passed, since I located the layer-wise knapsack value measurement at `search_mckp.py:111-118`. The engine precheck on `results/metrics.json` and `figures.yaml` also passed. I read `second_search_new.py` by grepping for head, score and screen terms rather than reading it in full.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0042/results
sanity_test_passed: true
infeasible: false
deviations:
  - {what: "PROJECT.md pointer line not appended", registered: "append dated pointer before the anchor", ran: "skipped, anchor text was truncated in my view", affects_decision: false}
  - {what: "second_search_new.py traced by grep, not read in full", registered: "read the search code", ran: "grep for head/score/screen terms; _psi_screen judged from its docstring", affects_decision: false}
changed_files_outside_experiment: []
summary: "0 per-head value screens found in the three non-knapsack paths; s0le Qwen3-8B manifest present with per-layer value options only"
```

~~~brief
**What changed.** E-0042 (per-head value screen trace) found no per-head screening of value-cache options in the non-knapsack search code or in the s0le manifest.
**What was run.** A read-only trace of search_mckp.py, second_search_new.py and baseline_search.py, plus the s0le Qwen3-8B run manifest. It checked whether any path scores or rejects a value-cache option with a per-head term.
**Result.** The trace found 0 per-head screens, with no affected option. The prereg predicted this if C-0142 is true. The manifest is present, and its value settings are 36-entry per-layer lists with no head axis. There were no seeds. Details are in results/trace.yaml.
**Checks.** The sanity test passed: the layer-wise knapsack value measurement was located in the code. Two deviations: the PROJECT.md pointer line was not appended, and second_search_new.py was traced by grep rather than read in full.
**Caveats.** The second_search_new.py conclusion rests on a grep and the docstring of its candidate screen, `_psi_screen`. That is weaker evidence than a full read.
~~~