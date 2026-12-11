E-0038 is still running and has no accuracy result yet. You called me back between two jobs, not after the run finished.

- **Done:** the move menu, the 16 scoring windows and the fresh panel (221 question clusters for each of the 6 tasks) were built in 8 CPU jobs. All 1,914 weight-to-cache connections were scored in 8 L40S jobs of 0.265 GPU-hours each.
- **Running:** one GPU job that ranks the moves, scores each distinct candidate on the 16 held-out windows, and locks one pick per arm. After it, the driver submits 12 A100 verdict jobs (one per task and pick) and then the bounds step.
- **To check first:** the ranking log shows the same top-8 score values for both arms (0.2872 down to 0.2561). The values are the same, but the arms may still have picked different connections. If they picked the same ones, both arms lock the same configuration and the contrast is exactly zero by design. I'll know when `results/rank/rank.json` syncs back after this job ends.
- **Correction:** the smoke-test job does have its compute record in `jobs.jsonl` (0.276 GPU-hours), so I removed that deviation from the report.

```exec-report
status: running
gpu_h_used: 2.45
results_dir: experiments/E-0038/results
sanity_test_passed: true
infeasible: false
deviations:
  - what: "Traced source roles"
    registered: "upstream weight setting (any projection)"
    ran: "o_proj, gate_proj, up_proj, down_proj sources only; q/k/v sources not traced (contribution passes through the KIVI attention, not re-runnable without cache side effects); same menu for both arms"
    affects_decision: false
  - what: "Pick rule within each arm"
    registered: "rank the feasible move menu; ties by canonical arch hash"
    ran: "top 8 edges with distinct endpoints; per edge the partner pair with the smallest canonical arch hash"
    affects_decision: false
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/t13_dependency_poc.py (new file)
summary: "Menu, fresh panel and all 1914 edge traces done (8 x 0.265 GPU-h); rank/objective/lock job running, then 12 A100 verdict jobs and analysis via code/driver.sh."
```

~~~brief
**What changed.** E-0038 (dependency-guided placement vs matched placement) has finished its first two steps. The move menu, the 16 scoring windows and the fresh six-task panel (221 question clusters per task) are built, and all 1,914 weight-to-cache connections are scored. There is no accuracy result yet.
**What was run.** For each connection we restored one earlier weight's full-precision contribution only where a later key or value projection reads it. We recorded how much the model's top-two logit gap changed. One job is now ranking the moves, picking 8 per arm, scoring the picks on 16 held-out windows and locking the best pick per arm. The two arms are measured ranking and scores shuffled within depth and role groups. The verdict on the fresh panel follows on A100 GPUs.
**Result.** None yet. The highest connection scores were 0.287 down to 0.256 logits of average margin change. Both arms' top-8 score values were the same.
**Checks.** The smoke test passed earlier: the planted effect was reproduced to 1e-15, the identity patch and repeat pass gave zero change, bytes were equal, and the measurement and scoring windows share no conversations. All 1,914 of 1,914 connections were traced. Measured compute so far is about 2.4 GPU-hours, against a 12 GPU-hour cap.
**Caveats.** The two arms' top-8 score values are identical. If they also picked the same connections, the shuffle did not move the top of the ranking, so both arms will lock the same configuration and the contrast will be exactly zero by design. This will be checked when the ranking file arrives.
~~~