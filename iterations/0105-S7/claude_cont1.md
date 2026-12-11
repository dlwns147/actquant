E-0034 (pooled recovery from half-batch compression search) is finished: the claimed policy, allocation coverage, recovered less gain than the strongest rival in every slice and under every single-round deletion. All 22 sanity checks passed. The precheck still reports one issue, which I left as is and explain below.

- **Results:** allocation coverage trails the best rival, the score ranker, by 35.4 percentage points overall and 76.8 points in the late rounds (100–200). The best case across deletions is still 18.7 points behind, so the prereg's kill indicator is 1 and both win indicators are 0.
- **Precheck:** it says each of the three indicators has 1 unit, against the "520" it reads from the prereg's Size line. The prereg defines a single search trace with one pooled value per indicator; 520 is the number of seed evaluations. I didn't add fake units and listed this as a deviation instead. The per-deletion advantages are in `results/per_unit.jsonl`.
- **Compute record:** the engine logged the smoke-test job as using 1 GPU (0.24 GPU-hours), but it ran on the CPU partition, so real GPU use is 0.

The full report is in `experiments/E-0034/exec_report.md`, and the figures are in `results/figures/`.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0034/results
sanity_test_passed: true
infeasible: false
deviations: ["Smoke-test wrapper was stopped by a 10-min shell timeout during cpu_job.sh cleanup (the Python run had finished in 6.6 s); the engine adopted the job as gpus 1 / 0.243 gpu_h, but it ran on the CPU partition with no GPU", "Uniform expectation computed as sum(w_k*(I-s_k))/I instead of (I-sum(w_k*s_k))/I after the smoke test, to remove a -2e-16 rounding artifact (mathematically identical)", "Precheck flags 1 unit per indicator vs '520' from the Size line; the prereg defines a single search trace with single pooled indicators (520 = seed evaluations), so no artificial units were added"]
changed_files_outside_experiment: ["/login2-data/leesangjun/SJ/actquant/search/tests/rloop/pooled_feasible_cover_replay.py (new)"]
summary: "Full 200-round replay passed all 22 sanity checks; allocation_cover trails the strongest rival (score_rank) by -35.4 pp overall and -76.8 pp late; max overall advantage over all deletions is -18.7 pp, so overall_no_advantage=1 and both margin indicators=0."
```

~~~brief
**What changed.** E-0034 (pooled recovery from half-batch compression search) ran in full. Allocation coverage recovered 35.0% of the available gain overall and 9.1% in late rounds. The best simpler policy, a nearest-neighbour score ranker, recovered 70.3% and 86.0%.
**What was run.** A CPU-only replay of one logged Qwen3-8B compression search: 200 batches of 50 proposals, scored at ten memory caps. In each batch, five policies each chose 25 proposals before seeing their scores: allocation coverage (the claimed policy), memory-distance coverage, the first 25, the exact expected result of a random choice, and the score ranker. Each policy's recovered gain was compared with what scoring all 50 proposals recovers, pooled over all rounds and over rounds 100–200. It was then recomputed with each productive round removed one at a time.
**Result.** The prereg predicted that coverage would beat the best rival by at least +10 percentage points in both slices under every round deletion. Observed: its smallest advantage was −53.4 points overall and −84.3 points late. Its largest overall advantage was −18.7 points, which meets the prereg's kill condition of at most 0 points. All numbers come from one search trace; there are no seeds to repeat.
**Checks.** All 22 sanity checks passed. They include the archive boundaries, the final minima matching the stored results, a planted row recovering exactly 50% under random choice, memory-cap eligibility, picks that stay the same when scores or row order are shuffled, and the inclusive decision boundaries.
**Caveats.** There is only one search trace, so variation between searches is unknown. The engine's file check expected 520 units per decision indicator, but the design has one pooled value per indicator; this is reported as a deviation. The smoke-test job is recorded as using one GPU, but it ran on the CPU partition and used none.
~~~