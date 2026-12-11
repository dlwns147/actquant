E-0040 (the deployment-cap batch-gain replay) is finished, and the decision indicators are withheld as the prereg requires. On the Llama trajectory, the target score at the 5.762 GiB cap is already in the 520-row seed set, so that cell is uninformative. In the other three cells, the joint cap-gain rule never reached the target in two and tied the fastest comparator in the third, with a lead of 0 evaluations. All sanity and input checks passed, and the engine's precheck passes.

| Cell | Cap gain (evaluations to target) | Fastest comparator |
|---|---|---|
| Llama 5.155 GiB | never reached (replay total 4975) | 3150 |
| Llama 5.762 GiB | uninformative: target in seed set | — |
| Qwen 5.155 GiB | never reached (replay total 5000) | 4925 |
| Qwen 5.762 GiB | 4425 | 4425 |

- **Win and kill metrics:** the prereg says to leave them out, but the precheck requires values. I wrote both as 0 with `decision_withheld: 1`, which matches the prereg's "uninformative cell, keep hypothesized" outcome. This is listed as a deviation.
- **Cap gain vs singleton cap-gain rank:** the two rules picked the same shortlist in 197 of 199 Llama rounds and all 200 Qwen rounds, so the greedy step added almost nothing.
- **Files changed outside the experiment folder:** the new replay script and one dated pointer line in `PROJECT.md`, as the operations section requires.

The full report is `experiments/E-0040/exec_report.md`; the figures are in `experiments/E-0040/results/figures/`.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0040/results
sanity_test_passed: true
infeasible: false
deviations:
  - {what: "hypervolume tie threshold", registered: "port of elite_search.py magnitude HVI (1% tie there)", ran: "tie 0, same strict improvement as cap_gain; no tunable parameter", affects_decision: false}
  - {what: "seed boundary verification", registered: "verify append boundaries", ran: "also read each archive's own seed_stats file (not in prereg input list) to confirm 520 seed rows", affects_decision: false}
  - {what: "withheld decision indicators", registered: "omit win/kill indicators unless all four cells are informative", ran: "written as 0 with decision_withheld=1 because the engine requires values; Llama@5.762 target is in the seed set", affects_decision: false}
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/deployment_cap_gain_replay.py
  - /login2-data/leesangjun/SJ/actquant/search/PROJECT.md
summary: "Replay of 199 Llama + 200 Qwen rounds; all checks passed; decision withheld (Llama 5.762 GiB target in seed set); cap_gain missed Llama@5.155 and Qwen@5.155 targets and tied the fastest rival at Qwen@5.762 (4425 evaluations, lead 0)."
```

~~~brief
**What changed.** E-0040 (batch gain at deployment memory caps) ran on both search trajectories. The joint cap-gain rule never got ahead of the fastest simple rule at the two main memory caps. The decision is withheld because one of the four cells cannot be judged.
**What was run.** A deterministic replay of the logged search proposals: 199 rounds for Llama-3.1-8B and 200 rounds for Qwen3-8B. Each round, seven rules each picked up to 25 proposals before seeing their scores. These were joint cap gain plus five rivals (singleton cap-gain rank, predicted-score rank, closeness to a cap, first 25 in archived order and hypervolume improvement) and a per-cap "most memory under the cap" control. The replay counted how many complete evaluations each rule needed before its picks contained the best archived score that fits under 5.155 GiB and under 5.762 GiB.
**Result.** The prediction needed a lead of at least 25 evaluations in all four cells. Llama at 5.155 GiB: cap gain never reached the target (the replay costs 4975 evaluations); predicted-score rank and closeness to a cap reached it after 3150. Llama at 5.762 GiB: the target was already among the 520 starting rows, so the cell is uninformative. Qwen3 at 5.155 GiB: cap gain never reached the target (out of 5000), while closeness to a cap and first 25 reached it after 4925. Qwen3 at 5.762 GiB: every rule, cap gain included, reached it after 4425, a lead of 0. Cap gain picked the same set as the simpler singleton cap-gain rank in 197 of 199 Llama rounds and all 200 Qwen3 rounds.
**Checks.** All planted sanity tests passed: the greedy known answer of 1.6, exact-cap inclusion, a planted late hit against a right-censored miss, and the hypervolume calculation against an exact union of boxes. All input checks passed: protocol, seed boundary, round boundaries, finite scores and recomputed memory. The 50 unlogged Llama rows at the end do not change either main target. Deviations: the hypervolume rule has no 1 percent tie threshold, and the withheld win and kill values are written as 0 with a withheld flag.
**Caveats.** There is one trajectory per model and no repeat runs, so a single late pick decides each cell. The two trajectories come from different search generators.
~~~