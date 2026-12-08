# Exec report — E-0020: not run

The engine checked the prereg's inputs before the run: inputs named on the prereg's `- Inputs:` line do not exist: /NAS/SJ/actquant/rloop/experiments/E-0013/results/panel/panel_items.jsonl. No model call and no compute were spent. The owning thread redesigns the experiment (build the input first, or depend on the experiment that produces it).

```exec-report
status: failed
gpu_h_used: 0.0
infeasible: true
sanity_test_passed: false
summary: "inputs named on the prereg's `- Inputs:` line do not exist: /NAS/SJ/actquant/rloop/experiments/E-0013/results/panel/panel_items.jsonl"
```

~~~brief
**What changed.** E-0020 was not run: inputs named on the prereg's `- Inputs:` line do not exist: /NAS/SJ/actquant/rloop/experiments/E-0013/results/panel/panel_items.jsonl.
~~~
