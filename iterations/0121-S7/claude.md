E-0038's one-item smoke run passed all its checks, and the full run is now going in the background. There are no accuracy numbers yet.

The smoke test failed at first because the runner script didn't exist. I wrote it as `tests/rloop/t13_dependency_poc.py` and ran it on one real calibration window on an L40S:
- **Plant test:** on a small synthetic model with a known error on one connection, the measured logit change matched the planted one to within 1e-15, and the larger planted error ranked first.
- **Identity patch and repeat forward:** both changed the margin by exactly 0.
- **Matched move pair:** byte counts and per-role setting counts were unchanged, with 4 settings edited.
- **Split overlap:** the measurement window shares no conversations with the 16 scoring windows.
- **Timing:** 2.4 s per traced connection; peak memory 19.7 GiB. The whole run should take about 3.6 GPU-hours against the 12 GPU-hour cap.

`code/driver.sh` chains the remaining steps, all through the job command: build the move menu and the fresh 221-cluster-per-task panel, trace about 1,900 connections across 8 GPU jobs, score and lock the two picks, run the verdict on A100s, then compute the bounds. Its log is `results/logs/driver.log`.

There are three deviations from the prereg:
- **Source roles:** only o_proj, gate_proj, up_proj and down_proj are traced. The q/k/v projections act through the quantized attention cache, which I can't re-run without changing the cache. Both arms use the same menu.
- **Pick rule:** each arm takes its top 8 distinct connections, not its top 8 moves. Ranking whole moves would draw all 8 endpoints from one connection.
- **Unmeasured smoke compute:** my 10-minute command timeout killed the job wrapper while the job waited in the queue. The job itself finished, but its compute (about 0.01 GPU-hours) has no row in `jobs.jsonl`.

```exec-report
status: running
gpu_h_used: 0.06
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
  - what: "Smoke job compute record"
    registered: "all compute through the job command"
    ran: "smoke ran through the job command but its wrapper was killed by a client timeout while queued; Slurm job completed (log 20261204-165428_e1b55a_cpu_job.log) with no jobs.jsonl row (~0.01 GPU-h)"
    affects_decision: false
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/t13_dependency_poc.py (new file)
summary: "Smoke passed (plant error 7.8e-16, identity 0, bytes and counts equal, no split overlap, 2.4 s/edge, ~3.6 GPU-h projected); full chain (menu, panel, 8 trace shards, objective, lock, A100 verdict, bounds) started detached via code/driver.sh."
```

~~~brief
**What changed.** E-0038 (dependency-guided placement vs matched placement) now has a working runner, and its one-item smoke test passed. The full run is in progress, so there are no accuracy numbers yet.
**What was run.** The test uses one real 16,384-token calibration window on Qwen3-8B, starting from the stored 5.762 GiB pick. Each move pairs a weight swap with a later cache swap. A move is scored by how much the model's top-two logit gap changes when one earlier weight's full-precision contribution is restored only where a later key or value projection reads it. The full run will rank 1,914 such connections, compare the measured ranking against the same scores shuffled among connections with the same depth and role, lock the better pick of each arm on 16 held-out windows, and score both picks on 221 fresh question clusters per task across six tasks.
**Result.** No accuracy result yet. In the smoke test, two matched connections scored 0.228 and 0.212 logits of average margin change. The 5.762 GiB starting pick had a token-mean divergence from full precision of 0.0060 on one held-out window.
**Checks.** All passed. A synthetic two-path model reproduced the planted effect to 1e-15 and ranked it correctly. Restoring nothing changed nothing, and repeating a forward pass gave identical results. Bytes and per-role setting counts were unchanged by the moves. The measurement and scoring windows share no conversations. Deviations: only o, gate, up and down projections are traced as sources. Each arm takes its top 8 distinct connections rather than its top 8 moves. About 0.01 GPU-hours of smoke compute went unrecorded because the job wrapper was cut off while the job was queued.
**Caveats.** Smoke-test connection scores sit in a narrow range (0.21–0.23), so the measured ranking may differ little from the shuffled one. The size of that difference will only be known after tracing. If both arms lock the same pick, the contrast is exactly zero by design.
~~~